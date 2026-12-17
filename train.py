"""Train one Dueling Double DQN agent.

python train.py --setting normal --seed 0 --obs base --decision minute --episodes 30000 --out runs/

Training days use seeds SEED_TRAIN + seed*1e6 + episode; checkpoints are selected on 50 fixed
validation days (SEED_VAL + i) by mean daily penalty (the training objective); test days
(SEED_TEST + i) are never seen during training or selection.
"""
import argparse, json, os, time
import numpy as np
import torch

from config import make_config, SEED_TRAIN, SEED_VAL
from echo_env import EchoEnv
from agent import Agent, HP
from metrics import day_metrics


def run_episode(env, agent, seed, args, learn=True):
    obs = env.reset(seed)
    counts = env.counts(obs)
    term, losses = False, []
    g = args.gamma
    while not term:
        a = agent.act(obs, counts, greedy=not learn)
        if args.decision == 'minute':
            obs2, r, term = env.rl_step(a)
            R, disc = r, g
        else:
            obs2, rs, term = env.rl_step_event(a)
            if args.discount == 'per_minute':        # SMDP: same objective as the minute model
                R = sum(rj * g ** j for j, rj in enumerate(rs)); disc = g ** len(rs)
            else:                                     # one discount per decision
                R = sum(rs); disc = g
        counts2 = env.counts(obs2)
        if learn:
            agent.remember(obs, a, R, obs2, counts2, 0.0 if term else disc)
            if agent.mem.n > HP['BATCH_SIZE'] * 10:
                losses.append(agent.optimize())
        obs, counts = obs2, counts2
    return env.total_penalty, (np.mean(losses) if losses else np.nan)


def validate(env, agent, args, n=50):
    pens, ww = [], []
    for i in range(n):
        p, _ = run_episode(env, agent, SEED_VAL + i, args, learn=False)
        pens.append(p); ww.append(day_metrics(env)['wwait_mean'])
    return float(np.mean(pens)), float(np.mean(ww))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', default='normal', choices=['normal', 'scarce', 'abundant'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--obs', default='base', choices=['base', 'augmented'])
    ap.add_argument('--decision', default='minute', choices=['minute', 'event'])
    ap.add_argument('--discount', default='per_minute', choices=['per_minute', 'per_decision'])
    ap.add_argument('--gamma', type=float, default=HP['GAMMA'])
    ap.add_argument('--episodes', type=int, default=30000)
    ap.add_argument('--val_every', type=int, default=500)
    ap.add_argument('--out', default='runs')
    ap.add_argument('--sens', default=None, help='train on a sensitivity variant from config.SENSITIVITY')
    ap.add_argument('--override', default=None,
                    help='JSON dict of parameter overrides, e.g. \'{"noshow": 0.2, "reward": {"idle": 5}}\'')
    ap.add_argument('--name', default=None, help='extra label for the run directory (recommended with --override)')
    args = ap.parse_args()

    tag = f"{args.setting}_{args.obs}_{args.decision}_s{args.seed}"
    if args.sens:
        tag = f"{args.setting}+{args.sens}_{args.obs}_{args.decision}_s{args.seed}"
    if args.name:
        tag += f"_{args.name}"
    out = os.path.join(args.out, tag)
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    overrides = json.loads(args.override) if args.override else None
    cfg = make_config(args.setting, args.sens, overrides=overrides)
    env = EchoEnv(cfg, args.obs)
    agent = Agent(env.obs_dim, env.obs_scale(), seed=1000 + args.seed, device=dev)
    meta = dict(vars(args), tag=tag, device=str(dev), obs_dim=env.obs_dim, obs_scale=env.obs_scale().tolist(),
                hp=HP, config=cfg,
                started=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=2, default=str)

    t0, best = time.time(), np.inf
    curve = open(os.path.join(out, 'curve.csv'), 'w'); curve.write('episode,penalty,eps,loss,lr\n')
    val = open(os.path.join(out, 'val.csv'), 'w'); val.write('episode,val_penalty,val_wwait\n')
    for ep in range(1, args.episodes + 1):
        agent.eps = max(HP['EXPLORATION_MIN'], HP['EXPLORATION_MAX'] * HP['EXPLORATION_DECAY'] ** ep)
        pen, loss = run_episode(env, agent, SEED_TRAIN + args.seed * 1_000_000 + ep, args)
        curve.write(f"{ep},{pen:.1f},{agent.eps:.4f},{loss:.5f},{agent.opt.param_groups[0]['lr']:.2e}\n")
        if ep % args.val_every == 0 or ep == args.episodes:
            vp, vw = validate(env, agent, args)
            val.write(f'{ep},{vp:.2f},{vw:.3f}\n'); val.flush(); curve.flush()
            if vp < best:
                best = vp
                torch.save(agent.net.state_dict(), os.path.join(out, 'best.pth'))
            print(f'[{tag}] ep {ep} train_pen {pen:.0f} val_pen {vp:.1f} val_wwait {vw:.2f} '
                  f'eps {agent.eps:.3f} {(time.time() - t0) / 3600:.2f} h', flush=True)
    torch.save(agent.net.state_dict(), os.path.join(out, 'final.pth'))
    meta.update(finished=time.strftime('%Y-%m-%d %H:%M:%S'), wall_hours=(time.time() - t0) / 3600,
                best_val_penalty=best)
    json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=2, default=str)


if __name__ == '__main__':
    main()
