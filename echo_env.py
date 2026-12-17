"""Unified echo-lab simulator used by BOTH the rule-based policies and the RL agent.

  * one class, one set of input distributions and one reward for every policy;
  * independent random-number streams per source, and all per-patient randomness
    (no-show, arrival offset, exam duration) drawn at reset -> exact common random
    numbers (CRN) across policies on the same day; breaks and lunch are deterministic
    (staggered schedule, see reset);
  * the true arrival time is kept ('arrival'); 'priority_time' is the time used for queue priority;
  * truncated-gamma durations sampled by exact inverse CDF;
  * all parameters come from a config dict (config.py).
"""
import math
from functools import lru_cache
import numpy as np
import simpy
from scipy.stats import gamma as _gamma

from rule_policies import RulePolicies

NUM_ACTION = 3                 # 0, 1 or 2 patients per class per minute
N_ACTIONS = NUM_ACTION ** 6    # 729
BASE_OBS_DIM = 13
AUG_OBS_DIM = 20


class TruncGamma:
    def __init__(self, k, theta, lo, hi, scale=1.0):
        self.k, self.theta, self.lo, self.hi, self.scale = k, theta, lo, hi, scale
        self.clo = _gamma.cdf(lo, k, scale=theta)
        self.chi = _gamma.cdf(hi, k, scale=theta)

    def sample(self, u):
        return self.scale * float(_gamma.ppf(self.clo + u * (self.chi - self.clo), self.k, scale=self.theta))

    def cdf(self, x):
        x = np.clip(np.asarray(x, float) / self.scale, self.lo, self.hi)
        return (_gamma.cdf(x, self.k, scale=self.theta) - self.clo) / (self.chi - self.clo)

    def p_finish_within(self, elapsed, window):
        """P(D <= elapsed + window | D > elapsed); the agent knows the distribution, not D."""
        f0, f1 = self.cdf(elapsed), self.cdf(elapsed + window)
        return float((f1 - f0) / max(1e-9, 1.0 - f0))


def build_template(cfg):
    """Return a list of (schedule_minute, is_fetal) for the fixed daily template.
    lpch36 (main): fetal exams on the half hour 08:30-14:30 (7 per day), as in every fetal appointment of the
    observed week; non-fetal slots of the 38-slot template. lpch38: 38-slot template (fetal 08:15-16:15)."""
    assert cfg['template'] in ('lpch36', 'lpch38'), 'unknown template'
    slots = []
    for t in range(cfg['close'] - cfg['open']):
        if cfg['template'] == 'lpch38' and (t - 15) % 60 == 0:
            slots.append((t, True))
        if cfg['template'] == 'lpch36' and (t - 30) % 60 == 0 and t <= 390:
            slots.append((t, True))
        if t % 30 == 0:
            n = 2 if (150 <= t <= 270) or (360 <= t <= 450) else 1      # 10:30-12:30 and 14:00-15:30
            slots += [(t, False)] * n
        if t in (165, 225):                                             # 10:45 and 11:45
            slots.append((t, False))
    if not cfg['fetal_enabled']:
        slots = [s for s in slots if not s[1]]
    return slots


@lru_cache(maxsize=None)
def valid_actions(c):
    """Valid actions of a state.
    c = first ten observation entries as a tuple of ints."""
    s = c
    out = []
    fetal_pair = min(s[6], s[8])
    for i in range(min(fetal_pair + 1, s[0] + 1, NUM_ACTION)):
        for j in range(min(fetal_pair + 1 - i, s[1] + 1, NUM_ACTION)):
            for k in range(min(fetal_pair + 1 - i - j, s[2] + 1, NUM_ACTION)):
                for l in range(min(s[6] + s[7] + 1 - i - j - k, s[8] + s[9] + 1 - i - j - k, s[3] + 1, NUM_ACTION)):
                    for m in range(min(s[6] + s[7] + 1 - i - j - k - l, s[8] + s[9] + 1 - i - j - k - l,
                                       s[4] + 1, NUM_ACTION)):
                        for n in range(min(s[6] + s[7] + 1 - i - j - k - l - m,
                                           s[8] + s[9] + 1 - i - j - k - l - m, s[5] + 1, NUM_ACTION)):
                            out.append(i * 243 + j * 81 + k * 27 + l * 9 + m * 3 + n)
    return tuple(out)


def decode_action(a):
    d = []
    for p in (243, 81, 27, 9, 3, 1):
        d.append(a // p)
        a %= p
    return d


class EchoEnv(RulePolicies):
    def __init__(self, cfg, obs_mode='base'):
        self.cfg = cfg
        self.obs_mode = obs_mode
        dur = cfg['duration']
        mk = lambda p: TruncGamma(p['k'], p['theta'], p['lo'], p['hi'], dur.get('scale', 1.0))
        self.tg = {'yes': mk(dur['fetal'] or dur['all']), 'no': mk(dur['nonfetal'] or dur['all'])}
        self.obs_dim = AUG_OBS_DIM if obs_mode == 'augmented' else BASE_OBS_DIM

    # ------------------------------------------------------------------ setup
    def reset(self, seed, reservation=None):
        cfg = self.cfg
        streams = np.random.SeedSequence(int(seed)).spawn(8)
        r_arr, r_nos, r_dur, r_leave, r_brk, self.rng_alloc, r_add, r_book = [np.random.default_rng(s) for s in streams]
        self.env = simpy.Environment()
        self.seed = int(seed)
        self.total_penalty = 0.0
        self.pen_trace = []
        self.count_trace = []      # per minute: waiting on-time, late, early, fetal, non-fetal; available fetal rooms,
                                   # fetal sonographers, non-fetal rooms, non-fetal sonographers (recording only)
        self.waiting_at_close = None
        self.state = {'patients': [], 'sonographers': [], 'rooms': []}
        self.reserved_fetal_pair, self.reserved_nonfetal_pair = [], []

        slots = [(s, f, False) for s, f in build_template(cfg)]
        if cfg.get('booking_rate', 1.0) < 1.0:                # partially booked day (own random stream)
            slots = [x for x, u in zip(slots, r_book.random(len(slots))) if u < cfg['booking_rate']]
        if cfg['addon_rate_per_hour'] > 0:                     # unscheduled add-ons, 08:00-16:00
            t = 0.0
            while True:
                t += r_add.exponential(60.0 / cfg['addon_rate_per_hour'])
                if t >= 480:
                    break
                slots.append((int(math.ceil(t)), False, True))
        slots.sort(key=lambda x: (x[0], not x[1], x[2]))
        arr = cfg['arrival']
        for num, (sched, fetal, addon) in enumerate(slots):
            u_ns = r_nos.random()
            comp = 0 if r_arr.random() < arr['w'][0] else 1
            off = arr['mu'][comp] + arr['sd'][comp] * arr['sd_scale'] * r_arr.normal()
            dur = self.tg['yes' if fetal else 'no'].sample(r_dur.random())
            if addon:
                a, noshow = sched, False
            else:
                a = max(0, math.ceil(sched - arr['reference_lead'] + off))
                noshow = u_ns < cfg['noshow']
            arrives = (not noshow) and a <= cfg['close']
            self.state['patients'].append({
                'patient number': num, 'status': 'incoming', 'Schedule time': sched,
                'waiting time': 0, 'priority_time': 'NA', 'fetal': 'yes' if fetal else 'no',
                'reservation': [], 'addon': addon, 'noshow': noshow,
                'arrival': a if arrives else None, 'duration': dur,
                'start': None, 'end': None, 'son': None, 'room': None})
        for p in self.state['patients']:
            if p['arrival'] is None:
                continue
            if p['arrival'] == 0:
                p['priority_time'] = 0
                p['status'] = 'waiting(early)' if 0 - p['Schedule time'] < -cfg['ontime_window'] else 'waiting(ontime)'
            else:
                self.env.process(self._arrive(p))

        nb, nn = cfg['fetal_sonographers'], cfg['nonfetal_sonographers']
        sons = [{'sonographer number': 0, 'fetal': 'yes (reserved)', 'status': 'available'}]
        for i in range(nb - 1):
            sons.append({'sonographer number': i + 1, 'fetal': 'yes',
                         'status': 'available' if r_leave.random() < 1 - cfg['leave_rate'] else 'leave'})
        sons.append({'sonographer number': nb, 'fetal': 'no', 'status': 'available'})
        for i in range(nn - 1):
            sons.append({'sonographer number': i + 1 + nb, 'fetal': 'no',
                         'status': 'available' if r_leave.random() < 1 - cfg['leave_rate'] else 'leave'})
        for s in sons:
            s['break times'] = 2 if cfg['breaks'] else 0     # 15-min breaks still to take (state feature)
            s['k_done'] = 0
            s['rest_due'] = []
        self.state['sonographers'] = sons
        rooms = [{'room number': 0, 'fetal': 'yes (reserved)', 'status': 'available'}]
        for i in range(cfg['fetal_rooms'] - 1):
            rooms.append({'room number': i + 1, 'fetal': 'yes', 'status': 'available'})
        for i in range(cfg['nonfetal_rooms']):
            rooms.append({'room number': i + cfg['fetal_rooms'], 'fetal': 'no', 'status': 'available'})
        self.state['rooms'] = rooms
        self.unreserved_room = list(rooms)
        self.unreserved_sonographer = list(sons)
        # Fixed rests (General Info sheet: one 30-min and two 15-min breaks per sonographer), always taken in
        # full. Deterministic, no random draws, identical in every policy: working sonographers are ordered
        # fetal-capable / other alternately; for each rest type the i-th sonographer's rest is due at
        # start + gap * i; an idle sonographer goes at once, a busy one when the current exam ends.
        fl = [x for x in sons if x['fetal'] != 'no' and x['status'] != 'leave']
        nl = [x for x in sons if x['fetal'] == 'no' and x['status'] != 'leave']
        order = [x for pair in zip(fl, nl) for x in pair] + fl[len(nl):] + nl[len(fl):]
        rests = []
        if cfg['breaks']:
            b = cfg['breaks']
            rests += [('break_am', b['am'], b['gap'], b['len']), ('break_pm', b['pm'], b['gap'], b['len'])]
        if cfg['lunch']:
            rests.append(('lunch', cfg['lunch']['start'], cfg['lunch']['gap'], cfg['lunch']['len']))
        for kind, start, gap, length in rests:
            for i, x in enumerate(order):
                x[kind + '_at'] = start + gap * i
                self.env.process(self._rest_due(x, kind, length))
        self._convert_early_patients()
        if reservation is not None:
            self._make_reservations(*reservation)
        return self.obs()

    def _arrive(self, p):
        # visible at env.now == arrival
        yield self.env.timeout(p['arrival'] - 1)
        p['priority_time'] = p['arrival']
        d = p['arrival'] - p['Schedule time']
        w = self.cfg['ontime_window']
        p['status'] = 'waiting(late)' if d > w else ('waiting(early)' if d < -w else 'waiting(ontime)')

    def _rest_due(self, s, kind, length):
        """At s[kind + '_at'] the rest falls due: an idle sonographer goes at once, a busy one as soon as the
        current exam (or previous rest) ends. Rests are fixed, always taken in full and in due order; idle
        time does not count as rest."""
        yield self.env.timeout(s[kind + '_at'])
        s['rest_due'].append((kind, length))
        if s['status'] == 'available':
            self._release(s)

    def _rest(self, s, kind, length):
        s['status'] = 'break'
        s[kind + '_start'] = self.env.now
        yield self.env.timeout(length)
        if kind.startswith('break'):
            s['break times'] -= 1
        self._release(s)

    def _release(self, son):
        """End of an exam or a rest (or a rest falling due while idle): take the next due rest, if any."""
        if son['rest_due']:
            kind, length = son['rest_due'].pop(0)
            self.env.process(self._rest(son, kind, length))
            son['status'] = 'break'
        else:
            son['status'] = 'available'

    # ------------------------------------------------------------- dynamics
    def _choice(self, seq):
        return seq[int(self.rng_alloc.integers(len(seq)))]

    def _start_exam(self, s, r, p):
        pt = self.state['patients'][p]
        pt['status'] = 'testing'
        pt['start'] = self.env.now
        pt['son'], pt['room'] = s, r
        pt['waiting time'] = self.env.now - pt['priority_time']     # not used for metrics
        self.state['sonographers'][s]['status'] = 'working'
        self.state['rooms'][r]['status'] = 'working'
        self.env.process(self._exam(s, r, p))

    def _exam(self, s, r, p):
        pt = self.state['patients'][p]
        yield self.env.timeout(pt['duration'])
        pt['status'] = 'done'
        pt['end'] = self.env.now
        self.state['rooms'][r]['status'] = 'available'
        son = self.state['sonographers'][s]
        son['k_done'] += 1
        self._release(son)

    def _convert_early_patients(self):
        for p in self.state['patients']:
            if p['status'] == 'waiting(early)' and self.env.now - p['Schedule time'] >= -self.cfg['ontime_window']:
                p['status'] = 'waiting(ontime)'
                p['priority_time'] = self.env.now

    def _rl_action(self, action_int):
        """RL action decoding."""
        now = self.env.now
        a = decode_action(action_int)
        P = self.state['patients']
        queues = {'ontime': [p for p in P if p['status'] == 'waiting(ontime)'],
                  'late': [p for p in P if p['status'] == 'waiting(late)'],
                  'early': [p for p in P if p['status'] == 'waiting(early)']}
        S, R = self.state['sonographers'], self.state['rooms']
        fet = lambda x: x['fetal'] in ('yes', 'yes (reserved)')
        son_f = [s for s in S if fet(s) and s['status'] == 'available']
        room_f = [r for r in R if fet(r) and r['status'] == 'available']
        son_all = [s for s in S if s['status'] == 'available']
        room_all = [r for r in R if r['status'] == 'available']
        keys = {'ontime': lambda x: (now - x['priority_time']) if x['priority_time'] > x['Schedule time'] else (now - x['Schedule time']),
                'late': lambda x: now - x['priority_time'],
                'early': lambda x: now - x['Schedule time']}
        order = [('ontime', 'yes'), ('late', 'yes'), ('early', 'yes'), ('ontime', 'no'), ('late', 'no'), ('early', 'no')]
        for (q, f), n in zip(order, a):
            for _ in range(n):
                cand = [p for p in queues[q] if p['fetal'] == f]
                if not cand:
                    break
                pt = max(cand, key=keys[q])
                if f == 'yes':
                    if not son_f or not room_f:
                        break
                    s, r = self._choice(son_f), self._choice(room_f)
                else:
                    if not son_all or not room_all:
                        break
                    nfr = [r for r in room_all if r['fetal'] == 'no']
                    nfs = [s for s in son_all if s['fetal'] == 'no']
                    r = self._choice(nfr) if nfr else self._choice(room_all)
                    s = self._choice(nfs) if nfs else self._choice(son_all)
                queues[q].remove(pt)
                son_all.remove(s); room_all.remove(r)
                if s in son_f: son_f.remove(s)
                if r in room_f: room_f.remove(r)
                self._start_exam(s['sonographer number'], r['room number'], pt['patient number'])

    def _penalty(self):
        cfg, w = self.cfg, self.cfg['reward']
        now = self.env.now
        S, R, P = self.state['sonographers'], self.state['rooms'], self.state['patients']
        fet = lambda x: x['fetal'] in ('yes', 'yes (reserved)')
        unused_fetal = any(s['status'] == 'available' and fet(s) for s in S) and \
            any(r['status'] == 'available' and fet(r) for r in R)
        unused = any(s['status'] == 'available' for s in S) and any(r['status'] == 'available' for r in R)
        pen = 0.0
        if now >= cfg['close']:
            pen += w['after_close'] * sum('waiting' in p['status'] for p in P)
        if now >= cfg['horizon']:
            pen += w['at_end'] * sum(p['status'] in ('waiting(ontime)', 'waiting(late)', 'testing') for p in P)
        for p in P:
            # a waiting patient is penalized from max(arrival, slot) on, the same reference as the reported
            # waiting time (metrics.py); early arrivals converted to on-time at slot-10 are not penalized
            # before their slot
            if p['status'] in ('waiting(ontime)', 'waiting(late)') and now >= max(p['arrival'], p['Schedule time']):
                pen += w['ontime'] if p['status'] == 'waiting(ontime)' else w['late']
                if (p['fetal'] == 'no' and unused) or (p['fetal'] == 'yes' and unused_fetal):
                    pen += w['idle']
        return pen

    def _advance(self, pen):
        if self.env.now == self.cfg['close'] and self.waiting_at_close is None:
            self.waiting_at_close = sum('waiting' in p['status'] for p in self.state['patients'])
        self.total_penalty += pen
        self.pen_trace.append(self.total_penalty)
        P = self.state['patients']
        w = [p for p in P if p['status'].startswith('waiting')]
        fet = lambda x: x['fetal'] in ('yes', 'yes (reserved)')
        av = lambda xs, f: sum(x['status'] == 'available' and fet(x) == f for x in xs)
        S, R = self.state['sonographers'], self.state['rooms']
        self.count_trace.append((sum(p['status'] == 'waiting(ontime)' for p in w), sum(p['status'] == 'waiting(late)' for p in w),
                                 sum(p['status'] == 'waiting(early)' for p in w), sum(p['fetal'] == 'yes' for p in w),
                                 sum(p['fetal'] == 'no' for p in w),
                                 av(R, True), av(S, True), av(R, False), av(S, False)))
        term = self.env.now >= self.cfg['horizon']
        self.env.run(until=self.env.now + 1)
        self._convert_early_patients()
        return term

    def rl_step(self, action_int):
        """One minute: apply the RL action, compute the penalty, advance."""
        self._convert_early_patients()
        self._rl_action(action_int)
        pen = self._penalty()
        term = self._advance(pen)
        return self.obs(), -pen, term

    def rl_step_event(self, action_int):
        """Event-driven variant: after the action, skip minutes in which 'do nothing' is the only
        valid action. Returns the list of per-minute rewards (for SMDP discounting)."""
        obs, r, term = self.rl_step(action_int)
        rewards = [r]
        while not term and len(valid_actions(self.counts(obs))) == 1:
            obs, r, term = self.rl_step(0)
            rewards.append(r)
        return obs, rewards, term

    def rule_step(self, policy):
        """One minute under rule-based Policy 1-6."""
        self._rule_action(policy)
        pen = self._penalty()
        term = self._advance(pen)
        return term

    def run_rule_day(self, seed, policy, reservation=None):
        self.reset(seed, reservation=reservation)
        while not self.rule_step(policy):
            pass

    # ---------------------------------------------------------- observation
    def obs(self):
        P, S, R = self.state['patients'], self.state['sonographers'], self.state['rooms']
        c = lambda st, f: sum(1 for p in P if p['status'] == st and p['fetal'] == f)
        fet = lambda x: x['fetal'] in ('yes', 'yes (reserved)')
        o = [c('waiting(ontime)', 'yes'), c('waiting(late)', 'yes'), c('waiting(early)', 'yes'),
             c('waiting(ontime)', 'no'), c('waiting(late)', 'no'), c('waiting(early)', 'no'),
             sum(s['status'] == 'available' and fet(s) for s in S),
             sum(s['status'] == 'available' and s['fetal'] == 'no' for s in S),
             sum(r['status'] == 'available' and fet(r) for r in R),
             sum(r['status'] == 'available' and r['fetal'] == 'no' for r in R),
             sum(s['status'] == 'leave' and fet(s) for s in S),
             sum(s['status'] == 'leave' and s['fetal'] == 'no' for s in S),
             self.env.now]
        if self.obs_mode == 'augmented':
            t = self.env.now
            up = lambda f, h: sum(1 for p in P if p['status'] == 'incoming' and p['fetal'] == f
                                  and t < p['Schedule time'] <= t + h)
            fin_f = fin_o = 0.0
            for p in P:
                if p['status'] == 'testing':
                    pr = self.tg[p['fetal']].p_finish_within(t - p['start'], 10)
                    if fet(R[p['room']]):
                        fin_f += pr
                    else:
                        fin_o += pr
            o += [up('yes', 30), up('no', 30), up('yes', 60), up('no', 60), fin_f, fin_o,
                  sum(s['break times'] > 0 and s['status'] != 'leave' for s in S)]
        return np.array(o, dtype=np.float32)

    # count helpers used by the ported rule code (return value of _rule_action)
    def _n(self, st, f):
        return sum(1 for p in self.state['patients'] if p['status'] == st and p['fetal'] == f)
    def _ontime_waiting_fetal_patients(self): return self._n('waiting(ontime)', 'yes')
    def _late_waiting_fetal_patients(self): return self._n('waiting(late)', 'yes')
    def _early_waiting_fetal_patients(self): return self._n('waiting(early)', 'yes')
    def _ontime_waiting_nonfetal_patients(self): return self._n('waiting(ontime)', 'no')
    def _late_waiting_nonfetal_patients(self): return self._n('waiting(late)', 'no')
    def _early_waiting_nonfetal_patients(self): return self._n('waiting(early)', 'no')

    @staticmethod
    def counts(obs):
        return tuple(int(x) for x in obs[:10])

    def obs_scale(self):
        cfg = self.cfg
        nf_r = max(1, cfg['fetal_rooms']); nn_r = max(1, cfg['nonfetal_rooms'])
        nf_s = max(1, cfg['fetal_sonographers']); nn_s = max(1, cfg['nonfetal_sonographers'])
        sc = [10, 10, 10, 10, 10, 10, nf_s, nn_s, nf_r, nn_r, nf_s, nn_s, cfg['horizon']]
        if self.obs_mode == 'augmented':
            sc += [5, 5, 5, 5, nf_r, nn_r, nf_s + nn_s]
        return np.array(sc, dtype=np.float32)

    # -------------------------------------------------------------- export
    def day_export(self):
        """Realized randomness of the day (patients, arrivals, durations)."""
        cfg, w = self.cfg, self.cfg['ontime_window']
        S = self.state['sonographers']
        fet = lambda x: x['fetal'] in ('yes', 'yes (reserved)')
        pts = []
        for p in self.state['patients']:
            if p['arrival'] is None:
                continue
            d = p['arrival'] - p['Schedule time']
            cat = 'late' if d > w else ('early' if d < -w else 'ontime')
            pts.append({'id': p['patient number'], 'fetal': p['fetal'] == 'yes', 'schedule': p['Schedule time'],
                        'arrival': p['arrival'], 'duration': p['duration'], 'category': cat,
                        'weight': cfg['metric_weight'][cat]})
        return {'seed': self.seed, 'config': cfg['name'], 'horizon': cfg['horizon'],
                'resources': {'fetal_rooms': cfg['fetal_rooms'], 'rooms': cfg['fetal_rooms'] + cfg['nonfetal_rooms'],
                              'fetal_sonographers': sum(fet(s) and s['status'] != 'leave' for s in S),
                              'sonographers': sum(s['status'] != 'leave' for s in S)},
                'patients': pts}
