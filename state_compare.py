"""State-by-state comparison of the RL agent with Policy 2 (paper, Section 7).

Policy 2 runs the day; at every minute the agent is asked what it would do in exactly the same
state, so the two decisions are compared on identical states (no counterfactual roll-out).
P2 can start more than two patients of one class in one minute; those minutes are flagged.

python state_compare.py --run runs/normal_base_minute_s0 --days 50 --out results/state_compare_s0.csv
"""
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from config import make_config, SEED_TEST
from echo_env import EchoEnv, valid_actions, decode_action
from evaluate import load_model

CLASSES = ['fetal_ontime', 'fetal_late', 'fetal_early', 'nonfetal_ontime', 'nonfetal_late', 'nonfetal_early']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--ckpt', default='best')
    ap.add_argument('--setting', default='normal'); ap.add_argument('--days', type=int, default=50)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    net, meta = load_model(a.run, a.ckpt)
    scale = np.asarray(meta['obs_scale'], np.float32)
    env = EchoEnv(make_config(a.setting), meta['obs'])
    rows = []
    for d in range(a.days):
        env.reset(SEED_TEST + d)
        term = False
        while not term:
            obs = env.obs()
            va = valid_actions(env.counts(obs))
            if len(va) > 1:
                with torch.no_grad():
                    q = net(torch.as_tensor((obs / scale)[None])).numpy()[0]
                rl = decode_action(va[int(np.argmax(q[list(va)]))])
            else:
                rl = [0] * 6
            p2 = env._rule_action(2)                        # P2's served counts per class (same order)
            pen = env._penalty()
            term = env._advance(pen)
            if len(va) > 1:
                rows.append({'day': d, 'minute': int(obs[12]), **{f'obs_{i}': float(x) for i, x in enumerate(obs)},
                             **{f'p2_{c}': int(x) for c, x in zip(CLASSES, p2)},
                             **{f'rl_{c}': int(x) for c, x in zip(CLASSES, rl)},
                             'agree': [min(x, 2) for x in p2] == list(rl), 'p2_exceeds_cap': max(p2) > 2})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    df.to_csv(a.out, index=False)
    summ = {'decision_minutes': len(df), 'agreement': float(df.agree.mean()),
            'rl_serves_fewer': float((df[[f'rl_{c}' for c in CLASSES]].sum(axis=1) < df[[f'p2_{c}' for c in CLASSES]].clip(upper=2).sum(axis=1)).mean()),
            'rl_serves_more': float((df[[f'rl_{c}' for c in CLASSES]].sum(axis=1) > df[[f'p2_{c}' for c in CLASSES]].clip(upper=2).sum(axis=1)).mean()),
            'by_class_mean_rl_minus_p2': {c: float((df[f'rl_{c}'] - df[f'p2_{c}'].clip(upper=2)).mean()) for c in CLASSES}}
    json.dump(summ, open(a.out.replace('.csv', '.summary.json'), 'w'), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == '__main__':
    main()
