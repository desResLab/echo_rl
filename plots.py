"""All figures from the CSV outputs (no simulation here).

python plots.py --results results/normal.csv --runs "runs/normal_*" --mip_gap tables/normal/mip_gap.csv \
                --sens tables/sensitivity/sensitivity_vs_P2.csv --out figures/normal
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
GRAY, BLUE, ORANGE = '#888780', '#185FA5', '#D85A30'


def label(p):
    return p.replace('RL:', 'RL ').replace('_', ' ')


def violin(df, out, metric='wwait_mean', ylabel='Weighted waiting time per patient (min)'):
    from stats import add_seed_average
    df = add_seed_average(df)
    pols = [p for p in ['P1', 'P2', 'P3', 'P4'] if p in set(df.policy)]
    pols += sorted(p for p in df.policy.unique() if p.endswith('(seed-avg)'))
    data = [df[df.policy == p][metric].dropna().values for p in pols]
    fig, ax = plt.subplots(figsize=(1.1 * len(pols) + 2, 3.2))
    parts = ax.violinplot(data, showmedians=True)
    for i, b in enumerate(parts['bodies']):
        b.set_facecolor(ORANGE if pols[i].startswith('RL') else BLUE); b.set_alpha(0.45)
    ax.set_xticks(range(1, len(pols) + 1), [label(p) for p in pols], rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    fig.tight_layout(); fig.savefig(os.path.join(out, f'violin_{metric}.pdf')); plt.close(fig)


def reservation_grid(df, out):
    s = df[df.policy.str.match(r'P[56]_')].groupby('policy').wwait_mean.mean()
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
    for ax, fam in zip(axes, ['P5', 'P6']):
        for a, c in [(0, BLUE), (1, ORANGE)]:
            bs = [0.0, 0.25, 0.5, 0.75, 1.0]
            ys = [s.get(f'{fam}_a{a}_b{b}', np.nan) for b in bs]
            ax.plot([100 * b for b in bs], ys, 'o-', color=c, label=f'alpha = {100 * a}%')
        for ref, ls in [('P1', ':'), ('P2', '--')]:
            if ref in set(df.policy):
                ax.axhline(df[df.policy == ref].wwait_mean.mean(), color=GRAY, ls=ls, lw=1, label=ref)
        ax.set_title(f'Policy {fam[1]}'); ax.set_xlabel('beta (%)')
    axes[0].set_ylabel('Weighted waiting time (min)'); axes[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'reservation_alpha_beta.pdf')); plt.close(fig)


def learning_curves(run_glob, out, window=100):
    groups = {}
    for r in sorted(glob.glob(run_glob)):
        f = os.path.join(r, 'curve.csv')
        if not os.path.exists(f):
            continue
        g = re.sub(r'_s\d+$', '', os.path.basename(r))
        c = pd.read_csv(f)
        groups.setdefault(g, []).append(c.penalty.rolling(window, min_periods=1).mean().values)
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for g, curves in groups.items():
        n = min(map(len, curves)); M = np.array([c[:n] for c in curves])
        m, s = M.mean(0), M.std(0)
        ax.plot(np.arange(1, n + 1), m, lw=1, label=f'{g} ({len(curves)} seeds)')
        ax.fill_between(np.arange(1, n + 1), m - s, m + s, alpha=0.2)
    ax.set_xlabel('Episode'); ax.set_ylabel(f'Daily penalty ({window}-episode mean)'); ax.set_yscale('log')
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'learning_curves.pdf')); plt.close(fig)


def penalty_trace(trace_csv, out):
    if not os.path.exists(trace_csv):
        return
    t = pd.read_csv(trace_csv, index_col=0)
    cols = [c for c in ['P1', 'P2', 'P3', 'P4'] if c in t.columns]
    rl = [c for c in t.columns if c.startswith('RL:')]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for c in cols:
        ax.plot(t.index, t[c], lw=1, label=c)
    if rl:
        groups = {}
        for c in rl:
            groups.setdefault(re.sub(r'_s\d+$', '', c), []).append(t[c].values)
        for g, v in groups.items():
            ax.plot(t.index, np.mean(v, 0), lw=1.5, ls='--', label=label(g) + ' (seed-avg)')
    ax.axvline(540, color=GRAY, lw=0.8, ls=':')
    ax.set_xlabel('Minutes after 08:00'); ax.set_ylabel('Mean cumulative penalty'); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'penalty_over_day.pdf')); plt.close(fig)


def waiting_counts(path, out):
    """Mean number of waiting patients per minute by category (paper's resource/patient plots)."""
    if not os.path.exists(path):
        return
    c = pd.read_csv(path)
    c['group'] = c.policy.map(lambda x: re.sub(r'_s\d+$', '', x))
    c = c.groupby(['group', 'minute']).mean(numeric_only=True).reset_index()
    show = [g for g in ['P1', 'P2', 'P3', 'P4'] if g in set(c.group)] + sorted(g for g in set(c.group) if g.startswith('RL:'))
    cats = ['waiting_ontime', 'waiting_late', 'waiting_early', 'waiting_fetal', 'waiting_nonfetal']
    fig, axes = plt.subplots(1, len(cats), figsize=(3 * len(cats), 2.8), sharex=True)
    for ax, cat in zip(axes, cats):
        for g in show:
            d = c[c.group == g]
            ax.plot(d.minute, d[cat], lw=1, ls='--' if g.startswith('RL') else '-', label=label(g))
        ax.axvline(540, color=GRAY, lw=0.8, ls=':'); ax.set_title(cat.replace('waiting_', '').replace('nonfetal', 'non-fetal'))
        ax.set_xlabel('Minutes after 08:00')
    axes[0].set_ylabel('Mean waiting patients'); axes[-1].legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'waiting_patients_over_day.pdf')); plt.close(fig)


def daily_difference(df, out, base='P2'):
    """Per-day difference RL - P2 in weighted waiting time (paper's policy-comparison plot)."""
    from stats import add_seed_average
    df = add_seed_average(df)
    piv = df.pivot_table(index='day', columns='policy', values='wwait_mean')
    rl = [c for c in piv.columns if c.endswith('(seed-avg)')]
    if base not in piv or not rl:
        return
    fig, ax = plt.subplots(figsize=(6, 3))
    for c in rl:
        ax.hist(piv[c] - piv[base], bins=40, alpha=0.5, label=label(c))
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel(f'Daily weighted wait, RL minus {base} (min)'); ax.set_ylabel('Days'); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'daily_difference_vs_P2.pdf')); plt.close(fig)


def state_comparison(glob_pat, out):
    files = sorted(glob.glob(glob_pat)) if glob_pat else []
    files = [f for f in files if not f.endswith('summary.json')]
    if not files:
        return
    d = pd.concat(pd.read_csv(f).assign(run=os.path.basename(f)) for f in files)
    d['hour'] = 8 + d.minute // 60
    a = d.groupby('hour').agree.mean()
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar(a.index, a.values, color=BLUE, alpha=0.6)
    ax.set_xlabel('Hour of day'); ax.set_ylabel('Share of decisions equal to P2'); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'state_comparison_agreement.pdf')); plt.close(fig)


def mip_gap(path, out):
    if not path or not os.path.exists(path):
        return
    g = pd.read_csv(path)
    g = g[g.policy.isin(['P1', 'P2', 'P3', 'P4']) | g.policy.str.endswith('(seed-avg)')].sort_values('gap_abs')
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(g) + 1))
    ax.barh([label(p) for p in g.policy], g.gap_abs, xerr=[g.gap_abs - g.gap_lo, g.gap_hi - g.gap_abs], color=BLUE, alpha=0.6)
    ax.set_xlabel('Gap to perfect-information bound (weighted wait-minutes per day)')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'mip_gap.pdf')); plt.close(fig)


def sensitivity(path, out, policies=('P1',)):
    if not path or not os.path.exists(path):
        return
    s = pd.read_csv(path)
    s = s[s.policy.isin(policies) | s.policy.str.endswith('(seed-avg)')]
    for pol, d in s.groupby('policy'):
        d = d.sort_values('config')
        fig, ax = plt.subplots(figsize=(5, 0.28 * len(d) + 1))
        y = np.arange(len(d))
        ax.errorbar(d.diff_mean, y, xerr=[d.diff_mean - d.ci_lo, d.ci_hi - d.diff_mean], fmt='o', color=BLUE, ms=3)
        ax.axvline(0, color=GRAY, lw=0.8)
        ax.set_yticks(y, [c.split('+')[-1] for c in d.config]); ax.set_xlabel(f'{label(pol)} minus P2, weighted wait (min)')
        fig.tight_layout(); fig.savefig(os.path.join(out, f'sensitivity_{re.sub(r"[^A-Za-z0-9]+", "_", pol)}.pdf'))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results'); ap.add_argument('--runs', default='')
    ap.add_argument('--mip_gap'); ap.add_argument('--sens'); ap.add_argument('--out', required=True)
    ap.add_argument('--state_compare', default='', help='glob of state_compare.py outputs')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.results:
        df = pd.read_csv(a.results)
        violin(df, a.out); violin(df, a.out, 'quota_sd', 'SD of exams per sonographer')
        reservation_grid(df, a.out)
        penalty_trace(a.results.replace('.csv', '.trace.csv'), a.out)
        waiting_counts(a.results.replace('.csv', '.counts.trace.csv'), a.out)
        daily_difference(df, a.out)
    if a.runs:
        learning_curves(a.runs, a.out)
    mip_gap(a.mip_gap, a.out)
    state_comparison(a.state_compare, a.out)
    sensitivity(a.sens, a.out)


if __name__ == '__main__':
    main()
