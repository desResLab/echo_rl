"""Paired statistics on common test days, RL aggregation over seeds, MIP gaps, LaTeX tables.

python stats.py --results results/normal.csv --mip results/mip_normal.csv --out tables/normal
python stats.py --sens "results/sens_*.csv" --out tables/sensitivity

Days are paired across policies (common random numbers), so policy differences are computed per day.
CIs: percentile bootstrap (10,000 resamples) over days; over seeds for RL seed variability.
RL with several seeds: 'RL:<group>' = per-day mean over seeds (paired with the baseline);
seed variability is reported separately (mean, IQM and bootstrap CI of per-seed means).
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd
from scipy import stats

METRICS = ['wwait_mean', 'wait_mean', 'wait_fetal', 'wait_nonfetal', 'wait_ontime', 'wait_late',
           'wait_p90', 'n_unserved', 'waiting_at_close', 'last_end', 'quota_mean', 'quota_sd', 'penalty',
           'jacc_on_time_start', 'jacc_arrival_to_start_median', 'jacc_on_time_end']
B = 10_000
RNG = np.random.default_rng(12345)


def boot_ci(x, stat=np.mean):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    idx = RNG.integers(0, len(x), (B, len(x)))
    s = stat(x[idx], axis=1) if stat is np.mean else np.apply_along_axis(stat, 1, x[idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def iqm(x, axis=None):
    x = np.sort(np.asarray(x, float), axis=-1)
    n = x.shape[-1]; lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return np.mean(x[..., lo:hi], axis=-1)


def rl_group(name):
    # 'RL:normal_base_event_s3' -> 'RL:normal_base_event'; a run label after the seed is kept ('..._s3_g0999' -> '..._g0999')
    return re.sub(r'_s\d+(?=_|$)', '', name) if name.startswith('RL:') else name


def add_seed_average(df):
    rl = df[df.policy.str.startswith('RL:')].copy()
    if rl.empty:
        return df
    rl['group'] = rl.policy.map(rl_group)
    num = [c for c in METRICS + ['wwait_total'] if c in rl.columns]
    keys = ['group', 'day'] + (['config'] if 'config' in rl.columns and rl.config.nunique() > 1 else [])
    avg = rl.groupby(keys)[num].mean().reset_index().rename(columns={'group': 'policy'})
    avg['policy'] = avg.policy + ' (seed-avg)'
    return pd.concat([df, avg], ignore_index=True)


def summarize(df, baseline):
    out, paired = [], []
    piv = {m: df.pivot_table(index='day', columns='policy', values=m) for m in METRICS if m in df.columns}
    for pol in sorted(df.policy.unique()):
        row = {'policy': pol, 'n_days': int(df[df.policy == pol].day.nunique())}
        for m, P in piv.items():
            x = P[pol].values
            row[m] = np.nanmean(x)
            row[m + '_lo'], row[m + '_hi'] = boot_ci(x)
        out.append(row)
        if pol != baseline and baseline in piv['wwait_mean']:
            for m in ['wwait_mean', 'wait_mean', 'wait_fetal', 'wait_nonfetal', 'n_unserved', 'penalty']:
                d = (piv[m][pol] - piv[m][baseline]).dropna().values
                lo, hi = boot_ci(d)
                p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
                paired.append({'policy': pol, 'metric': m, 'diff_mean': d.mean(), 'ci_lo': lo, 'ci_hi': hi,
                               'wilcoxon_p': p, 'frac_days_better': float(np.mean(d < 0))})
    return pd.DataFrame(out), pd.DataFrame(paired)


def seed_table(df):
    rl = df[df.policy.str.startswith('RL:') & ~df.policy.str.endswith('(seed-avg)')].copy()
    if rl.empty:
        return pd.DataFrame()
    rl['group'] = rl.policy.map(rl_group)
    per_seed = rl.groupby(['group', 'policy'])['wwait_mean'].mean().reset_index()
    rows = []
    for g, d in per_seed.groupby('group'):
        x = d.wwait_mean.values
        lo, hi = boot_ci(x)
        ilo, ihi = boot_ci(x, stat=lambda a: iqm(a)) if len(x) >= 4 else (np.nan, np.nan)
        rows.append({'group': g, 'n_seeds': len(x), 'mean': x.mean(), 'mean_lo': lo, 'mean_hi': hi,
                     'iqm': float(iqm(x)), 'iqm_lo': ilo, 'iqm_hi': ihi, 'best': x.min(), 'worst': x.max(),
                     'sd': x.std(ddof=1) if len(x) > 1 else np.nan})
    return pd.DataFrame(rows)


def mip_table(df, mip):
    x = df.merge(mip[['day', 'lb_wwait_total', 'status']], on='day')
    rows = []
    for pol, d in x.groupby('policy'):
        gap = d.wwait_total - d.lb_wwait_total
        lo, hi = boot_ci(gap.values)
        rows.append({'policy': pol, 'policy_wwait_total': d.wwait_total.mean(), 'lb_wwait_total': d.lb_wwait_total.mean(),
                     'gap_abs': gap.mean(), 'gap_lo': lo, 'gap_hi': hi,
                     'gap_rel': (d.wwait_total.sum() - d.lb_wwait_total.sum()) / d.wwait_total.sum(),
                     'violations': int((gap < -1e-6).sum()), 'days': len(d),
                     'days_lb_optimal': int((d.status == 'OPTIMAL').sum())})
    return pd.DataFrame(rows)


def val_select(df, runs_glob, baseline):
    """Validation-selected seed: in each RL group pick the seed whose best validation penalty (the
    criterion used to save best.pth) is lowest, using validation days only, then report that seed on
    the test days, paired with the baseline. Also reports how well validation ranks seeds on test."""
    val = {}
    for d in glob.glob(runs_glob):
        f = os.path.join(d, 'val.csv')
        if os.path.exists(f):
            val['RL:' + os.path.basename(d.rstrip('/'))] = pd.read_csv(f).val_penalty.min()
    rl = df[df.policy.isin(val.keys())].copy()
    if rl.empty:
        return pd.DataFrame()
    rl['group'] = rl.policy.map(rl_group)
    base = df[df.policy == baseline].set_index('day')
    rows = []
    for g, d in rl.groupby('group'):
        per = d.groupby('policy')[['wwait_mean', 'penalty']].mean()
        per['val_penalty'] = [val[p] for p in per.index]
        pick = per.val_penalty.idxmin()
        x = d[d.policy == pick].set_index('day')
        diff = (x.wwait_mean - base.wwait_mean).dropna().values
        lo, hi = boot_ci(diff)
        rho, rp = stats.spearmanr(per.val_penalty, per.penalty) if len(per) > 2 else (np.nan, np.nan)
        rows.append({'group': g, 'n_seeds': len(per), 'selected': pick, 'val_penalty': per.val_penalty[pick],
                     'test_wwait': per.wwait_mean[pick], 'test_rank_among_seeds': int((per.wwait_mean < per.wwait_mean[pick]).sum()) + 1,
                     'diff_vs_' + baseline: diff.mean(), 'ci_lo': lo, 'ci_hi': hi,
                     'wilcoxon_p': stats.wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0,
                     'spearman_val_vs_test_penalty': rho, 'spearman_p': rp})
    return pd.DataFrame(rows)


def latex_main(summ, paired, baseline, path):
    keep = [p for p in summ.policy if p in ('P1', 'P2', 'P3', 'P4') or p.endswith('(seed-avg)')]
    for fam in ('P5', 'P6'):                      # best reservation configuration of each family
        s = summ[summ.policy.str.startswith(fam)]
        if len(s):
            keep.append(s.sort_values('wwait_mean').policy.iloc[0])
    pw = paired[paired.metric == 'wwait_mean'].set_index('policy') if len(paired) else pd.DataFrame()
    lines = [r'\begin{tabular}{lcccccc}', r'\hline',
             r'Policy & Weighted wait (min) & $\Delta$ vs ' + baseline + r' [95\% CI] & Wilcoxon $p$ & Unserved & Quota SD & Last exam end \\',
             r'\hline']
    for p in keep:
        r = summ[summ.policy == p].iloc[0]
        if p in pw.index:
            q = pw.loc[p]; dl = f"{q.diff_mean:+.2f} [{q.ci_lo:+.2f}, {q.ci_hi:+.2f}]"; pv = f"{q.wilcoxon_p:.3g}"
        else:
            dl, pv = '--', '--'
        name = p.replace('_', r'\_').replace('RL:', 'RL ')
        lines.append(f"{name} & {r.wwait_mean:.2f} [{r.wwait_mean_lo:.2f}, {r.wwait_mean_hi:.2f}] & {dl} & {pv} & "
                     f"{r.n_unserved:.2f} & {r.quota_sd:.2f} & {r.last_end:.0f} \\\\")
    lines += [r'\hline', r'\end{tabular}']
    open(path, 'w').write('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results')
    ap.add_argument('--mip')
    ap.add_argument('--sens', help='glob of sensitivity result files')
    ap.add_argument('--boot', help='result file of evaluate.py --boot')
    ap.add_argument('--runs', help='glob of run directories (val.csv) for the validation-selected seed')
    ap.add_argument('--baseline', default='P2')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.results:
        df = add_seed_average(pd.read_csv(a.results))
        summ, paired = summarize(df, a.baseline)
        summ.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
        paired.to_csv(os.path.join(a.out, 'paired_vs_' + a.baseline + '.csv'), index=False)
        seed_table(df).to_csv(os.path.join(a.out, 'rl_seeds.csv'), index=False)
        latex_main(summ, paired, a.baseline, os.path.join(a.out, 'table_main.tex'))
        if a.runs:
            vs = val_select(df, a.runs, a.baseline)
            vs.to_csv(os.path.join(a.out, 'val_selected_seed.csv'), index=False)
            if not vs.empty:
                print(vs.round(3).to_string())
        if a.mip and os.path.exists(a.mip):
            mip_table(df, pd.read_csv(a.mip)).to_csv(os.path.join(a.out, 'mip_gap.csv'), index=False)
        print(summ[['policy', 'wwait_mean', 'wwait_mean_lo', 'wwait_mean_hi', 'n_unserved']].round(2).to_string())
    if a.boot:
        df = add_seed_average(pd.read_csv(a.boot))
        # rank seed-averaged RL against the rules; single seeds would make RL look better by selection
        df = df[~df.policy.str.startswith('RL:') | df.policy.str.endswith('(seed-avg)')]
        m = df.groupby(['config', 'policy']).wwait_mean.mean().unstack()
        best = m.idxmin(axis=1).value_counts(normalize=True).rename('share_of_replicates_best')
        diff = m.sub(m[a.baseline], axis=0)
        rows = pd.DataFrame({'mean_diff_vs_' + a.baseline: diff.mean(), 'q2.5': diff.quantile(0.025),
                             'q97.5': diff.quantile(0.975), 'share_better_than_' + a.baseline: (diff < 0).mean()})
        rows.join(best).to_csv(os.path.join(a.out, 'bootstrap_ranking.csv'))
        print(rows.join(best).round(3).to_string())
    if a.sens:
        rows = []
        for f in sorted(f for f in glob.glob(a.sens) if not f.endswith(('.trace.csv', '.config.json'))):
            df = add_seed_average(pd.read_csv(f))
            _, paired = summarize(df, a.baseline)
            paired = paired[paired.metric == 'wwait_mean'].copy()
            paired['config'] = df.config.iloc[0]
            rows.append(paired)
        if rows:
            pd.concat(rows).to_csv(os.path.join(a.out, 'sensitivity_vs_' + a.baseline + '.csv'), index=False)


if __name__ == '__main__':
    main()
