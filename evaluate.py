"""Evaluate rule-based policies and trained RL agents on common test days (CRN).

python evaluate.py --setting normal --days 365 --rules all --models "runs/normal_*" --out results/normal.csv
python evaluate.py --setting normal --sens noshow_0.30 --days 365 --rules all --models "runs/normal_*" \
                   --out results/sens_noshow_0.30.csv            # RL evaluated zero-shot
python evaluate.py --setting normal --days 100 --export_days days/normal   # day files for mip_bound.py

Output: one row per (policy, test day) with all metrics of metrics.day_metrics, plus a small
file <out>.trace.csv with the mean cumulative penalty per minute for each policy.
"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from config import make_config, bootstrap_config, SEED_TEST
from echo_env import EchoEnv
from metrics import day_metrics

COUNT_COLS = ['waiting_ontime', 'waiting_late', 'waiting_early', 'waiting_fetal', 'waiting_nonfetal',
              'avail_fetal_rooms', 'avail_fetal_sonographers', 'avail_nonfetal_rooms', 'avail_nonfetal_sonographers']

RULES = (['P1', 'P2', 'P3', 'P4'] +
         [f'P{p}_a{a}_b{b}' for p in (5, 6) for a in (0, 1) for b in (0.0, 0.25, 0.5, 0.75, 1.0)])


def parse_rule(label):
    if label in ('P1', 'P2', 'P3', 'P4'):
        return int(label[1]), None
    p, a, b = label.split('_')
    return int(p[1]), (int(a[1:]), float(b[1:]))


def load_model(run_dir, ckpt):
    import torch
    from agent import DuelingDQN
    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(run_dir, 'meta.json')))
    net = DuelingDQN(meta['obs_dim'])
    net.load_state_dict(torch.load(os.path.join(run_dir, f'{ckpt}.pth'), map_location='cpu'))  # fails loudly
    net.eval()
    return net, meta


def rl_day(env, net, meta, seed):
    import torch
    from echo_env import valid_actions
    scale = np.asarray(meta['obs_scale'], np.float32)
    obs, term = env.reset(seed), False
    while not term:
        va = valid_actions(env.counts(obs))
        if len(va) == 1:
            a = va[0]
        else:
            with torch.no_grad():
                q = net(torch.as_tensor((obs / scale)[None])).numpy()[0]
            a = va[int(np.argmax(q[list(va)]))]
        if meta['decision'] == 'event':
            obs, _, term = env.rl_step_event(a)
        else:
            obs, _, term = env.rl_step(a)


def worker(task):
    cfg, label, days, ckpt = task
    trace = np.zeros(cfg['horizon'] + 1)
    ctrace = np.zeros((cfg['horizon'] + 1, len(COUNT_COLS)))
    ctrace2 = np.zeros_like(ctrace)                 # sums of squares, for the standard deviation
    rows = []
    if label.startswith('RL:'):
        net, meta = load_model(label[3:], ckpt)
        env = EchoEnv(cfg, meta['obs'])
        name = 'RL:' + meta['tag']
    else:
        env = EchoEnv(cfg)
        pol, res = parse_rule(label)
        name = label
    for d in days:
        seed = SEED_TEST + d
        if label.startswith('RL:'):
            rl_day(env, net, meta, seed)
        else:
            env.run_rule_day(seed, pol, res)
        pt = np.asarray(env.pen_trace)
        trace[:len(pt)] += pt[:len(trace)]
        ct = np.asarray(env.count_trace, float)[:len(ctrace)]
        ctrace[:len(ct)] += ct
        ctrace2[:len(ct)] += ct ** 2
        m = day_metrics(env)
        m.update(config=cfg['name'], policy=name, day=d, seed=seed)
        rows.append(m)
    return rows, name, (trace, ctrace, ctrace2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', default='normal')
    ap.add_argument('--sens', default=None)
    ap.add_argument('--refit', default=None, help='data_summary.json from data_prep.py (for refit_* variants)')
    ap.add_argument('--days', type=int, default=365)
    ap.add_argument('--rules', default='all', help="'all', 'none' or comma list, e.g. P1,P2,P5_a1_b0.5")
    ap.add_argument('--models', default='', help='glob of run directories')
    ap.add_argument('--ckpt', default='best', choices=['best', 'final'])
    ap.add_argument('--workers', type=int, default=int(os.environ.get('NSLOTS', os.cpu_count() or 1)))
    ap.add_argument('--out', default=None)
    ap.add_argument('--export_days', default=None)
    ap.add_argument('--boot', default=None, help='input_bootstrap.json from data_prep.py (needs --refit)')
    ap.add_argument('--boot_n', type=int, default=50)
    ap.add_argument('--override', default=None,
                    help='JSON dict of parameter overrides applied after --sens, e.g. \'{"noshow": 0.2}\'')
    args = ap.parse_args()

    refit = json.load(open(args.refit)) if args.refit else None
    cfg = make_config(args.setting, args.sens, refit, overrides=json.loads(args.override) if args.override else None)
    if args.export_days:
        os.makedirs(args.export_days, exist_ok=True)
        env = EchoEnv(cfg)
        for d in range(args.days):
            env.reset(SEED_TEST + d)
            json.dump(env.day_export(), open(os.path.join(args.export_days, f'day_{d:04d}.json'), 'w'))
        print('exported', args.days, 'days to', args.export_days)
        if not args.out:
            return
    labels = [] if args.rules == 'none' else (RULES if args.rules == 'all' else args.rules.split(','))
    runs = sorted(glob.glob(args.models)) if args.models else []
    missing = [r for r in runs if not os.path.exists(os.path.join(r, f'{args.ckpt}.pth'))]
    if missing:                                     # a failed training run would otherwise drop a seed silently
        print(f'WARNING: {len(missing)} run(s) without {args.ckpt}.pth are skipped: {missing}', file=sys.stderr, flush=True)
    labels += ['RL:' + r for r in runs if r not in missing]
    chunks = np.array_split(np.arange(args.days), max(1, args.workers // max(1, len(labels)) + 1))
    if args.boot:                                   # one config per bootstrap refit of the inputs
        boots = json.load(open(args.boot))[:args.boot_n]
        cfgs = []
        for b, bt in enumerate(boots):
            c = bootstrap_config(args.setting, refit, bt); c['name'] = f'boot_{b:03d}'; cfgs.append(c)
        tasks = [(c, l, list(range(args.days)), args.ckpt) for c in cfgs for l in labels]
    else:
        tasks = [(cfg, l, list(c), args.ckpt) for l in labels for c in chunks if len(c)]
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = pool.map(worker, tasks)
    rows = [r for rr, _, _ in res for r in rr]
    traces, ctraces = {}, {}
    ctraces2 = {}
    for _, name, (tr, ct, ct2) in res:
        traces[name] = traces.get(name, 0) + tr
        ctraces[name] = ctraces.get(name, 0) + ct
        ctraces2[name] = ctraces2.get(name, 0) + ct2
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    tr = pd.DataFrame({k: v / args.days for k, v in traces.items()})
    tr.index.name = 'minute'
    tr.to_csv(args.out.replace('.csv', '.trace.csv'))
    long = []
    for k, v in ctraces.items():                       # mean and SD over days of each count, per minute
        mu = v / args.days
        sd = np.sqrt(np.maximum(ctraces2[k] / args.days - mu ** 2, 0) * args.days / max(args.days - 1, 1))
        long.append(pd.concat([pd.DataFrame(mu, columns=COUNT_COLS),
                               pd.DataFrame(sd, columns=[c + '_sd' for c in COUNT_COLS])], axis=1)
                    .assign(policy=k, minute=np.arange(len(v))))
    pd.concat(long).to_csv(args.out.replace('.csv', '.counts.trace.csv'), index=False)
    json.dump(cfg, open(args.out.replace('.csv', '.config.json'), 'w'), indent=2)
    print(f'{len(rows)} rows, {len(labels)} policies, {time.time() - t0:.0f}s -> {args.out}')


if __name__ == '__main__':
    main()
