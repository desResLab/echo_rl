"""Invariant tests for the unified simulator.  Run: python tests/test_env.py  (or pytest)"""
import os, sys, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from config import make_config, SENSITIVITY
from echo_env import EchoEnv, valid_actions
from evaluate import RULES, parse_rule

CFG = make_config('normal')


def run_policy(env, seed, label):
    if label == 'RL-random':
        rng = random.Random(seed)
        o, term = env.reset(seed), False
        while not term:
            o, _, term = env.rl_step(rng.choice(valid_actions(env.counts(o))))
    else:
        pol, res = parse_rule(label)
        env.run_rule_day(seed, pol, res)
    return env.state['patients'], env.state['sonographers']


def test_crn_identical_randomness():
    """Same day -> identical arrivals, no-shows, durations and leave under every policy."""
    env = EchoEnv(CFG)
    for seed in range(5):
        ref = None
        for label in ['P1', 'P2', 'P4', 'P5_a1_b0.5', 'P6_a0_b1.0', 'RL-random']:
            P, S = run_policy(env, seed, label)
            sig = ([(p['arrival'], p['noshow'], round(p['duration'], 9)) for p in P], [s['status'] == 'leave' for s in S])
            if ref is None:
                ref = sig
            assert sig == ref, f'randomness differs under {label}'


def test_feasibility_and_conservation():
    env = EchoEnv(CFG)
    for seed in range(20):
        for label in ['P1', 'P2', 'P3', 'P4', 'P5_a1_b1.0', 'P6_a1_b0.25', 'RL-random']:
            P, S = run_policy(env, seed, label)
            busy_room, busy_son = {}, {}
            for p in P:
                assert p['status'] in ('incoming', 'waiting(ontime)', 'waiting(late)', 'waiting(early)', 'testing', 'done')
                if p['arrival'] is None:
                    assert p['start'] is None and p['status'] == 'incoming'
                    continue
                if p['start'] is not None:
                    assert p['start'] >= p['arrival'], 'started before arrival'
                    if p['fetal'] == 'yes':
                        assert env.state['rooms'][p['room']]['fetal'] != 'no', 'fetal exam in non-fetal room'
                        assert env.state['sonographers'][p['son']]['fetal'] != 'no', 'fetal exam by non-fetal sonographer'
                    end = p['end'] if p['end'] is not None else 1e9
                    busy_room.setdefault(p['room'], []).append((p['start'], end))
                    busy_son.setdefault(p['son'], []).append((p['start'], end))
            for iv in list(busy_room.values()) + list(busy_son.values()):
                iv.sort()
                for (a0, a1), (b0, b1) in zip(iv, iv[1:]):
                    assert b0 >= a1 - 1e-9 or b0 >= np.ceil(a1) - 1e-9, 'resource double-booked'
            for s in S:
                if s['status'] == 'leave':
                    assert not any(p['son'] == s['sonographer number'] for p in P), 'sonographer on leave worked'


def test_noshow_rate_includes_early_morning():
    env = EchoEnv(CFG)
    ns = [p['noshow'] for seed in range(3000) for p in (env.reset(seed) is not None and env.state['patients'])
          if p['Schedule time'] == 0]
    assert abs(np.mean(ns) - CFG['noshow']) < 0.02


def test_all_configs_run():
    for name in ['normal', 'scarce', 'abundant']:
        EchoEnv(make_config(name)).run_rule_day(1, 2)
    for v, o in SENSITIVITY.items():
        if o is not None:
            env = EchoEnv(make_config('normal', v)); env.run_rule_day(1, 1); env.run_rule_day(1, 5, (1, 0.5))


def test_penalty_starts_at_metric_reference():
    """The waiting penalty of a patient starts at max(arrival, slot), the reference of the reported wait."""
    env = EchoEnv(CFG)
    for seed in range(20):
        env.reset(seed)
        steps = 0
        while steps < 400:
            now = env.env.now
            for p in env.state['patients']:
                if p['status'] in ('waiting(ontime)', 'waiting(late)') and now < max(p['arrival'], p['Schedule time']):
                    others = env.state['patients']
                    env.state['patients'] = [p]
                    try:
                        assert env._penalty() == 0.0, (seed, now, p['arrival'], p['Schedule time'])
                    finally:
                        env.state['patients'] = others
            if env.rule_step(2):
                break
            steps += 1


def test_rests_one_each_one_at_a_time():
    """Every working sonographer takes each rest (two 15-min breaks, one lunch) exactly once, in due order,
    never before it is due, and no exam overlaps a rest."""
    env = EchoEnv(CFG)
    kinds = {'break_am': CFG['breaks']['len'], 'break_pm': CFG['breaks']['len'], 'lunch': CFG['lunch']['len']}
    for seed in range(30):
        for label in ['P1', 'P2', 'P5_a1_b1.0', 'P6_a1_b1.0', 'RL-random']:
            P, S = run_policy(env, seed, label)
            work = [s for s in S if s['status'] != 'leave']
            for kind, L in kinds.items():
                assert all(kind + '_start' in s for s in work), f'a sonographer missed {kind}'
                assert all(s[kind + '_start'] >= s[kind + '_at'] - 1e-9 for s in work), f'{kind} before due'
                for s in work:
                    a0, a1 = s[kind + '_start'], s[kind + '_start'] + L
                    for p in P:
                        if p['start'] is not None and p['son'] == s['sonographer number']:
                            end = p['end'] if p['end'] is not None else 1e9
                            assert end <= a0 + 1e-6 or p['start'] >= a1 - 1e-6, f'exam during {kind}'
            assert all(s['break times'] == 0 for s in work)
            assert all(s['break_am_start'] < s['lunch_start'] < s['break_pm_start'] for s in work)


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f(); print('passed', name)
