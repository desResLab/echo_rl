"""Perfect-information (wait-and-see) lower bound on the weighted waiting time of a day.

For each exported test day (evaluate.py --export_days) solve, with all randomness known:
    min  sum_i w_i * max(0, S_i - r_i)  +  sum_i w_i * (H - r_i) * [i not started by H]
    s.t. S_i >= arrival_i
         at every minute: #fetal exams running <= min(fetal rooms, fetal-capable sonographers on duty)
                          #exams running       <= min(rooms, sonographers on duty)
with r_i = max(arrival_i, schedule_i). Only relaxations of the simulator are used (no breaks or lunch, no
room/sonographer identity, no per-minute action cap, durations rounded down), so the value is a valid
lower bound for ANY non-anticipative policy on that day. We report the solver's proven bound.

python mip_bound.py --days days/normal --out results/mip_normal.csv [--time_limit 300] [--workers 8]
"""
import argparse, glob, json, math, os, time
import pandas as pd
from ortools.sat.python import cp_model
from ortools.linear_solver import pywraplp


def solve_day(day, time_limit=300, workers=8):
    H = day['horizon']
    res = day['resources']
    cap_f = min(res['fetal_rooms'], res['fetal_sonographers'])
    cap = min(res['rooms'], res['sonographers'])
    m = cp_model.CpModel()
    obj, iv_all, iv_f = [], [], []
    for p in day['patients']:
        a, r, w = int(p['arrival']), max(int(p['arrival']), int(p['schedule'])), int(p['weight'])
        d = max(1, int(math.floor(p['duration'])))
        if a > H - 1:
            obj.append(w * max(0, H - r)); continue
        b = m.NewBoolVar('')
        s = m.NewIntVar(a, H - 1, '')
        iv = m.NewOptionalFixedSizeIntervalVar(s, d, b, '')
        wt = m.NewIntVar(0, H, '')
        m.Add(wt >= s - r).OnlyEnforceIf(b)
        m.Add(wt == 0).OnlyEnforceIf(b.Not())
        obj += [w * wt, w * max(0, H - r) * (1 - b)]
        iv_all.append(iv)
        if p['fetal']:
            iv_f.append(iv)
    if iv_f:
        m.AddCumulative(iv_f, [1] * len(iv_f), cap_f)
    m.AddCumulative(iv_all, [1] * len(iv_all), cap)
    m.Minimize(sum(obj))
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = time_limit
    sol.parameters.num_workers = workers
    sol.parameters.linearization_level = 2      # LP relaxation of the cumulative constraints: much tighter bounds
    t0 = time.time()
    st = sol.Solve(m)
    return {'lb_wwait_total': sol.BestObjectiveBound(),
            'ub_wwait_total': sol.ObjectiveValue() if st in (cp_model.OPTIMAL, cp_model.FEASIBLE) else float('nan'),
            'status': sol.StatusName(st), 'seconds': time.time() - t0, 'n_patients': len(day['patients'])}


def solve_day_ti(day, grid=1, time_limit=300):
    """Time-indexed MILP (SCIP); grid=1 is the exact 1-minute relaxation, grid>1 a coarser, faster one. Still a relaxation of the simulator:
    start buckets floor(t/grid) with cost at the bucket start (<= true cost), durations floored to
    whole buckets (a real schedule maps to a feasible bucket schedule: floor(s)+floor(d) <= floor(s+d)).
    The solver's dual bound is a valid lower bound even if the time limit is hit; its LP relaxation is
    much tighter than CP-SAT's on congested days."""
    H, g = day['horizon'], grid
    res = day['resources']
    cap_f = min(res['fetal_rooms'], res['fetal_sonographers'])
    cap = min(res['rooms'], res['sonographers'])
    T = (H - 1) // g + 1
    sol = pywraplp.Solver.CreateSolver('SCIP')
    sol.SetTimeLimit(int(time_limit * 1000))
    run_f = [[] for _ in range(T)]; run = [[] for _ in range(T)]
    obj = sol.Objective(); const = 0.0
    for p in day['patients']:
        a, r, w = int(p['arrival']), max(int(p['arrival']), int(p['schedule'])), int(p['weight'])
        q = max(1, int(p['duration'] // g))
        b0 = a // g
        xs = []
        for b in range(b0, T):
            x = sol.BoolVar('')
            obj.SetCoefficient(x, w * max(0, g * b - r))
            xs.append(x)
            for t in range(b, min(T, b + q)):
                run[t].append(x)
                if p['fetal']:
                    run_f[t].append(x)
        u = sol.BoolVar('')
        obj.SetCoefficient(u, w * max(0, H - r))
        sol.Add(sum(xs) + u == 1)
    for t in range(T):
        if run_f[t]:
            sol.Add(sum(run_f[t]) <= cap_f)
        if run[t]:
            sol.Add(sum(run[t]) <= cap)
    obj.SetMinimization()
    t0 = time.time()
    st = sol.Solve()
    return {'lb_ti': obj.BestBound(), 'ub_ti': obj.Value() if st in (sol.OPTIMAL, sol.FEASIBLE) else float('nan'),
            'status_ti': {sol.OPTIMAL: 'OPTIMAL', sol.FEASIBLE: 'FEASIBLE'}.get(st, str(st)),
            'seconds_ti': time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--time_limit', type=float, default=300)
    ap.add_argument('--workers', type=int, default=int(os.environ.get('NSLOTS', 8)))
    ap.add_argument('--cp_limit', type=float, default=30, help='CP-SAT time before the time-indexed fallback')
    ap.add_argument('--grid', type=int, default=1, help='minutes per bucket in the time-indexed fallback')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int, default=10 ** 9)
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.days, 'day_*.json')))[args.start:args.stop]
    rows = []
    for f in files:
        day = json.load(open(f))
        r = solve_day(day, min(args.cp_limit, args.time_limit), args.workers)
        if r['status'] != 'OPTIMAL':                  # congested day: add the time-indexed bound
            r.update(solve_day_ti(day, args.grid, args.time_limit))
            r['lb_cpsat'] = r['lb_wwait_total']
            r['lb_wwait_total'] = max(r['lb_cpsat'], r['lb_ti'])
        r.update(day=int(os.path.basename(f)[4:8]), seed=day['seed'], config=day['config'])
        rows.append(r)
        print(r, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == '__main__':
    main()
