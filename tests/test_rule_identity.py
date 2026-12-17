"""P5 with alpha=beta=0 must reproduce P1 exactly, and P6 with alpha=beta=0 must reproduce P2 exactly,
on every test day (same common random numbers). Checks every day-level metric.

python tests/test_rule_identity.py [n_days] [setting]
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import make_config, SEED_TEST
from echo_env import EchoEnv
from metrics import day_metrics


def run(env, pol, res, seed):
    env.run_rule_day(seed, pol, res)
    m = day_metrics(env)
    return {k: v for k, v in m.items() if isinstance(v, (int, float, np.integer, np.floating))}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 365
    settings = [sys.argv[2]] if len(sys.argv) > 2 else ['normal', 'scarce', 'abundant']
    ok = True
    for s in settings:
        env = EchoEnv(make_config(s))
        for a, b in (((5, (0, 0.0)), (1, None)), ((6, (0, 0.0)), (2, None))):
            bad = []
            for d in range(n):
                x, y = run(env, *a, SEED_TEST + d), run(env, *b, SEED_TEST + d)
                diff = [k for k in x if not (np.isnan(x[k]) and np.isnan(y[k])) and x[k] != y[k]]
                if diff:
                    bad.append((d, diff[:3]))
            print(f'{s}: P{a[0]}(0,0) vs P{b[0]}: {n - len(bad)}/{n} days identical', bad[:3])
            ok &= not bad
    print('PASS' if ok else 'FAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
