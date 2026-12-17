"""Day-level performance metrics, computed identically for every policy and for the MIP bound.

Waiting time (all policies):  wait = start - max(arrival, schedule), floored at 0.
  * no-shows (and patients who would arrive after 17:00) are excluded;
  * arrived patients never started by 19:00 are censored at the horizon: wait = H - max(arrival, schedule),
    and counted separately (n_unserved).
Weighted waiting time: weight 2 for on-time and early arrivals (early arrivals become on-time 10 min
before their slot), weight 1 for late arrivals (config['metric_weight']).
"""
import numpy as np


def day_metrics(env):
    cfg = env.cfg
    H, w_on = cfg['horizon'], cfg['ontime_window']
    P = env.state['patients']
    rows = []
    for p in P:
        if p['arrival'] is None:
            continue
        d = p['arrival'] - p['Schedule time']
        cat = 'late' if d > w_on else ('early' if d < -w_on else 'ontime')
        ref = max(p['arrival'], p['Schedule time'])
        served = p['start'] is not None
        wait = max(0.0, p['start'] - ref) if served else max(0.0, H - ref)
        rows.append((p, cat, wait, served, cfg['metric_weight'][cat]))
    n_arr = len(rows)
    W = np.array([r[2] for r in rows]) if rows else np.zeros(0)
    Wt = np.array([r[4] for r in rows]) if rows else np.zeros(0)
    sel = lambda f: np.array([f(r) for r in rows], bool) if rows else np.zeros(0, bool)
    mean = lambda m: float(W[m].mean()) if m.any() else np.nan
    wmean = lambda m: float((Wt[m] * W[m]).sum() / m.sum()) if m.any() else np.nan   # weighted, per class
    served = sel(lambda r: r[3])
    S = env.state['sonographers']
    working = [s for s in S if s['status'] != 'leave']
    quota = np.array([s['k_done'] + (1 if any(p['son'] == s['sonographer number'] and p['status'] == 'testing'
                                              for p in P) else 0) for s in working], float)
    st = [r[0] for r in rows if r[3]]
    out = {
        'n_scheduled': len(P), 'n_noshow': sum(p['noshow'] for p in P), 'n_arrived': n_arr,
        'n_served': int(served.sum()), 'n_unserved': int(n_arr - served.sum()),
        'wait_mean': float(W.mean()) if n_arr else np.nan,
        'wwait_mean': float((Wt * W).sum() / n_arr) if n_arr else np.nan,
        'wwait_total': float((Wt * W).sum()),
        'wwait_fetal': wmean(sel(lambda r: r[0]['fetal'] == 'yes')),
        'wwait_nonfetal': wmean(sel(lambda r: r[0]['fetal'] == 'no')),
        'wait_fetal': mean(sel(lambda r: r[0]['fetal'] == 'yes')),
        'wait_nonfetal': mean(sel(lambda r: r[0]['fetal'] == 'no')),
        'wait_ontime': mean(sel(lambda r: r[1] == 'ontime')),
        'wait_late': mean(sel(lambda r: r[1] == 'late')),
        'wait_early': mean(sel(lambda r: r[1] == 'early')),
        'wait_p90': float(np.percentile(W, 90)) if n_arr else np.nan,
        'quota_mean': float(quota.mean()) if len(quota) else np.nan,
        'quota_sd': float(quota.std()) if len(quota) else np.nan,
        'quota_max': float(quota.max()) if len(quota) else np.nan,
        'waiting_at_close': env.waiting_at_close if env.waiting_at_close is not None else 0,
        'last_end': max([p['end'] for p in P if p['end'] is not None], default=np.nan),
        'penalty': env.total_penalty,
        # metrics used in the JACC: Case Reports QI study (served patients only)
        'jacc_on_time_start': float(np.mean([p['start'] <= p['Schedule time'] for p in st])) if st else np.nan,
        'jacc_start_delay_median': float(np.median([p['start'] - p['Schedule time'] for p in st])) if st else np.nan,
        'jacc_arrival_to_start_median': float(np.median([p['start'] - p['arrival'] for p in st])) if st else np.nan,
        'jacc_scan_le_60': float(np.mean([p['duration'] <= 60 for p in st])) if st else np.nan,
        'jacc_on_time_end': float(np.mean([p['end'] is not None and p['end'] <= p['Schedule time'] + cfg['slot_length']
                                           for p in st])) if st else np.nan,
    }
    return out
