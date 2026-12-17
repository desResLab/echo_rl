"""Result figures of the paper from the CRC outputs (outputs.tgz).
Usage: python make_figs.py RESULTS_DIR OUT_DIR   (RESULTS_DIR holds results/ and tables/).
The data figures are made by orig_style_figs.py, sample_flow_fig.py and fetal_schedule_fig.py."""
import sys, os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

RES, OUT = sys.argv[1], sys.argv[-1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'lines.linewidth': 1.6,
                     'pdf.use14corefonts': True, 'font.family': 'sans-serif', 'font.sans-serif': ['Helvetica'], 'savefig.bbox': 'tight', 'axes.unicode_minus': False, 'savefig.pad_inches': 0.03})
INK, MUTED = '#2b2b2b', '#8a8a8a'
# colour-blind-safe palette without red-green pairs (aqua is a cyan; slate and brown replace green and red)
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#17becf', 'yellow': '#f2a600',
     'magenta': '#ee7fac', 'slate': '#4d5b7c', 'violet': '#6a4ce2', 'brown': '#8c6d31'}
POL_COL = {'P1': C['blue'], 'P2': C['orange'], 'P3': C['aqua'], 'P4': C['yellow'],
           'RL (event)': C['violet'], 'RL (per minute)': C['magenta'],
           'P5 (100%,100%)': C['slate'], 'P6 (100%,100%)': C['brown']}
W1, W2 = 3.35, 6.9            # one-column / two-column widths (in)
HOURS = [0, 120, 240, 360, 480, 600]
HLAB = ['8 AM', '10 AM', '12 PM', '2 PM', '4 PM', '6 PM']


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)


def hours(ax, xmax=660):
    ax.set_xticks(HOURS); ax.set_xticklabels(HLAB); ax.set_xlim(0, xmax)


def group(df):
    df = df.copy(); df['g'] = df['policy'].str.replace(r'_s\d+$', '', regex=True); return df


def rl_name(g):
    if not g.startswith('RL:'): return g
    _, rest = g.split(':'); s, obs, dec = rest.split('_')
    return f"RL ({'event' if dec == 'event' else 'per minute'}{', aug.' if obs == 'augmented' else ''})"


def pretty(p):
    if p.startswith('P5_') or p.startswith('P6_'):
        k, a, b = p.split('_'); a = int(float(a[1:]) * 100); b = int(float(b[1:]) * 100)
        return f'{k} ({a}%,{b}%)'
    return rl_name(p)


def daily(setting, metric='wwait_mean'):
    """per-day values; RL averaged over seeds day by day"""
    d = group(pd.read_csv(f'{RES}/results/{setting}.csv'))
    return d.groupby(['g', 'day'])[metric].mean().unstack(0)


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    r = np.random.default_rng(seed); m = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


# ------------------------------------------------------------------ per-policy daily dynamics
ct = pd.read_csv(f'{RES}/results/normal.counts.trace.csv')
def policy_panels(pol, tag):
    d = ct[ct.policy == pol].sort_values('minute'); m = d.minute
    fig, ax = plt.subplots(figsize=(2.3, 1.9))
    for col, lab, c in [('avail_fetal_rooms', 'fetal rooms', C['blue']), ('avail_fetal_sonographers', 'fetal sonographers', C['violet']),
                        ('avail_nonfetal_rooms', 'non-fetal rooms', C['orange']), ('avail_nonfetal_sonographers', 'non-fetal sonographers', C['yellow'])]:
        ax.plot(m, d[col], color=c, label=lab, lw=1.2)
    hours(ax); ax.set_ylabel('Available (mean)'); ax.set_xticks([0, 240, 480]); ax.set_xticklabels(['8 AM', '12 PM', '4 PM'])
    ax.legend(frameon=False, fontsize=5.8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=0.8); save(fig, f'{tag}_resources.pdf')
    for stat, suf, ylab in [('', 'mean', 'Waiting patients (mean)'), ('_sd', 'sd', 'Waiting patients (SD)')]:
        fig, ax = plt.subplots(figsize=(2.3, 1.9))
        for col, lab, c in [('waiting_ontime', 'on time', C['aqua']), ('waiting_late', 'late', C['orange']), ('waiting_early', 'early', C['blue']),
                            ('waiting_fetal', 'fetal', C['violet']), ('waiting_nonfetal', 'non-fetal', C['magenta'])]:
            ax.plot(m, d[col + stat], color=c, label=lab, lw=1.2)
        ax.set_xlim(0, 660); ax.set_xticks([0, 240, 480]); ax.set_xticklabels(['8 AM', '12 PM', '4 PM'])
        ax.set_ylabel(ylab); ax.legend(frameon=False, fontsize=5.8, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=3, handlelength=1.2, columnspacing=0.8)
        save(fig, f'{tag}_patients_{suf}.pdf')
for p in ['P1', 'P2', 'P3', 'P4']:
    policy_panels(p, p.lower())
for k in ['P5', 'P6']:
    for a in ['0', '1']:
        for b in ['0.0', '0.25', '0.5', '0.75', '1.0']:
            policy_panels(f'{k}_a{a}_b{b}', f'{k.lower()}_{a}_{int(float(b) * 100)}')

# ------------------------------------------------------------------ violins
def color_for(p):
    nm = pretty(p)
    if nm.startswith('RL (event'): return C['violet']
    if nm.startswith('RL (per'): return C['magenta']
    if nm.startswith('P5'): return C['slate']
    if nm.startswith('P6'): return C['brown']
    return POL_COL.get(nm, C['blue'])


def violin(setting, pols, fname, metric='wwait_mean', ylab='Weighted waiting time (min/patient)', h=2.6, wdt=W2):
    dd = daily(setting, metric)
    pols = [p for p in pols if p in dd.columns]
    fig, ax = plt.subplots(figsize=(wdt, h))
    data = [dd[p].dropna().values for p in pols]
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for i, b in enumerate(parts['bodies']):
        b.set_facecolor(color_for(pols[i]))
        b.set_alpha(0.45); b.set_edgecolor('none')
    ax.scatter(range(1, len(pols) + 1), [x.mean() for x in data], color=INK, s=12, zorder=3, label='mean')
    ax.set_xticks(range(1, len(pols) + 1)); ax.set_xticklabels([pretty(p) for p in pols], rotation=45, ha='right')
    ax.set_ylabel(ylab); ax.legend(frameon=False, loc='upper left'); ax.grid(axis='x', visible=False)
    save(fig, fname)
RULES = ['P1', 'P2', 'P3', 'P4'] + [f'{k}_a{a}_b{b}' for k in ['P5', 'P6'] for a in ['0', '1'] for b in ['0.0', '0.25', '0.5', '0.75', '1.0']]
violin('normal', RULES, 'violin_wait_rules.pdf', h=3.0)
violin('normal', RULES, 'violin_quota_rules.pdf', metric='quota_mean', ylab='Patients per sonographer', h=3.0)
RLN = ['RL:normal_base_minute', 'RL:normal_augmented_minute', 'RL:normal_base_event', 'RL:normal_augmented_event']
violin('normal', ['P1', 'P2', 'P3', 'P4'] + RLN, 'violin_wait_rl.pdf', wdt=W1 + 0.4, h=2.8)
violin('normal', ['P1', 'P2', 'P3', 'P4'] + RLN, 'violin_quota_rl.pdf', metric='quota_mean', ylab='Patients per sonographer', wdt=W1 + 0.4, h=2.8)
RLS = [r.replace('normal', 'scarce') for r in RLN]
violin('scarce', ['P1', 'P2', 'P3', 'P4', 'P6_a1_b1.0'] + RLS, 'violin_wait_scarce.pdf', wdt=W1 + 0.4, h=2.8)
violin('scarce', ['P1', 'P2', 'P3', 'P4', 'P6_a1_b1.0'] + RLS, 'violin_quota_scarce.pdf', metric='quota_mean', ylab='Patients per sonographer', wdt=W1 + 0.4, h=2.8)
RLA = [r.replace('normal', 'abundant') for r in RLN]
violin('abundant', ['P1', 'P2', 'P5_a1_b1.0', 'P6_a1_b1.0'] + RLA, 'violin_wait_abundant.pdf', wdt=W1 + 0.4, h=2.8)

# ------------------------------------------------------------------ learning curves (mean over seeds +- range, 200-episode moving average)
def learning(setting, fname):
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for cfg, col in [('base_minute', C['magenta']), ('augmented_minute', C['yellow']), ('base_event', C['violet']), ('augmented_event', C['aqua'])]:
        curves = []
        for f in sorted(glob.glob(f'{RES}/runs/{setting}_{cfg}_s*/curve.csv')):
            c = pd.read_csv(f); curves.append(c.penalty.rolling(200, min_periods=1).mean().values)
        if not curves: continue
        n = min(map(len, curves)); A = np.array([c[:n] for c in curves])
        ep = np.arange(1, n + 1); k = slice(0, n, 25); ep, A = ep[k], A[:, k]   # thin to keep the PDF small
        ax.plot(ep, np.median(A, 0), color=col, lw=1.2, label=f"{cfg.replace('_', ', ').replace('base', 'base').replace('minute', 'per minute')} ({len(curves)} seeds)")
        ax.fill_between(ep, A.min(0), A.max(0), color=col, alpha=0.15, lw=0)
    ax.set_xlabel('Episode (simulated day)'); ax.set_ylabel('Daily penalty (200-day average)')
    if setting == 'normal': ax.set_ylim(300, 1300)
    ax.legend(frameon=False, fontsize=6.5); save(fig, fname)
learning('normal', 'learning_normal.pdf'); learning('scarce', 'learning_scarce.pdf'); learning('abundant', 'learning_abundant.pdf')

# ------------------------------------------------------------------ cumulative penalty over the day
tr = pd.read_csv(f'{RES}/results/normal.trace.csv').set_index('minute')
fig, ax = plt.subplots(figsize=(W1, 2.4))
for p in ['P1', 'P2', 'P3', 'P4']:
    ax.plot(tr.index, tr[p].cumsum() if not tr[p].is_monotonic_increasing else tr[p], color=POL_COL[p], label=p, lw=1.2)
for cfg, lab in [('base_event', 'RL (event)'), ('base_minute', 'RL (per minute)')]:
    cols = [c for c in tr.columns if f'normal_{cfg}_s' in c]; v = tr[cols].mean(axis=1)
    ax.plot(tr.index, v.cumsum() if not v.is_monotonic_increasing else v, color=POL_COL[lab], label=lab, lw=1.4, ls='--')
ax.axvline(540, color=MUTED, lw=0.8, ls=':'); ax.text(545, ax.get_ylim()[1] * 0.05, '5 PM', fontsize=7, color=MUTED)
hours(ax); ax.set_ylabel('Cumulative penalty (mean)'); ax.legend(frameon=False, ncol=2)
save(fig, 'penalty_over_day.pdf')

# ------------------------------------------------------------------ fetal vs non-fetal
dfw = group(pd.read_csv(f'{RES}/results/normal.csv'))
fn = dfw.groupby(['g', 'day'])[['wwait_fetal', 'wwait_nonfetal']].mean().groupby('g').mean()
fig, ax = plt.subplots(figsize=(W1, 2.8))
pts = [('P1', 'P1'), ('P2', 'P2'), ('P3', 'P3'), ('P4', 'P4'), ('RL:normal_base_event', 'RL (event)'), ('RL:normal_base_minute', 'RL (per minute)')]
for g, lab in pts:
    x, y = fn.loc[g]; ax.scatter(x, y, color=POL_COL[lab], s=40, zorder=3, edgecolor='white', lw=1.5)
    off = {'P1': (6, 4), 'P2': (6, -11), 'RL (event)': (-40, -14), 'RL (per minute)': (-22, 8)}.get(lab, (6, 4))
    ax.annotate(lab, (x, y), xytext=off, textcoords='offset points', fontsize=7.5)
V = fn.loc[[g for g, _ in pts]]
xl = [V.wwait_fetal.min() - 0.5, V.wwait_fetal.max() + 0.5]; yl = [max(0, V.wwait_nonfetal.min() - 0.5), V.wwait_nonfetal.max() + 0.5]
ax.set_xlim(xl); ax.set_ylim(yl)
ax.set_xlabel('Fetal weighted waiting time (min)'); ax.set_ylabel('Non-fetal weighted waiting time (min)')
save(fig, 'fetal_vs_nonfetal.pdf')

# ------------------------------------------------------------------ state-by-state comparison (four days with the most disagreements)
sc = pd.read_csv(f'{RES}/results/state_compare/normal_base_event_s0.csv')
CLS = ['fetal_ontime', 'fetal_late', 'fetal_early', 'nonfetal_ontime', 'nonfetal_late', 'nonfetal_early']
SYM = ['$A_{f,t}$', '$A_{f,l}$', '$A_{f,e}$', '$A_{n,t}$', '$A_{n,l}$', '$A_{n,e}$']
dis = sc.groupby('day').agree.apply(lambda a: (~a.astype(bool)).sum()).sort_values(ascending=False)
for k, day in enumerate(dis.index[:4]):
    d = sc[sc.day == day]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(W1, 2.9), sharex=True, gridspec_kw={'height_ratios': [1.2, 1]})
    for j, (lab, c) in enumerate([('fetal waiting', C['violet']), ('non-fetal waiting', C['magenta'])]):
        v = d[[f'obs_{i}' for i in (range(0, 3) if j == 0 else range(3, 6))]].sum(1)
        a1.step(d.minute, v, where='post', color=c, label=lab, lw=1.2)
    a1.set_ylabel('Patients'); a1.legend(frameon=False, fontsize=6.5, loc='upper right')
    for i, cl in enumerate(CLS):
        diff = d[f'p2_{cl}'] - d[f'rl_{cl}']; m = diff != 0
        a2.scatter(d.minute[m], np.full(m.sum(), i), c=np.where(diff[m] > 0, C['blue'], C['orange']), s=22, marker='s')
    a2.set_yticks(range(6)); a2.set_yticklabels(SYM, fontsize=7); a2.set_ylim(-0.6, 5.6)
    a2.set_ylabel('P2 $-$ RL'); a2.grid(axis='y', visible=False)
    hours(a2); a1.set_title(f'Test day {day}: {dis[day]} of {len(d)} decision epochs differ', loc='left', fontsize=8)
    save(fig, f'state_compare_{"abcd"[k]}.pdf')

# ------------------------------------------------------------------ sensitivity: one-parameter sweeps (P2 and RL event)
def sweep(vals, files, xlab, fname_tag, xticks=None):
    for pol, tag in [('P2', 'P2'), ('RL:normal_base_event', 'RL')]:
        fig, ax = plt.subplots(figsize=(W1, 2.3))
        for metric, lab, c in [('wwait_fetal', 'fetal', C['violet']), ('wwait_nonfetal', 'non-fetal', C['magenta']),
                               ('wait_ontime', 'on time', C['aqua']), ('wait_late', 'late', C['orange'])]:
            mm, lo, hi = [], [], []
            for f in files:
                if tag == 'RL' and '/sens_' in f:   # RL panel: agents retrained in each scenario (sensrt_*, 5 seeds); base value = normal-setting agents
                    d = group(pd.read_csv(f.replace('/sens_', '/sensrt_'))); d = d[d.g.str.startswith('RL:') & d.g.str.endswith('_base_event')]
                else:
                    d = group(pd.read_csv(f)); d = d[d.g == pol]
                d = d.groupby('day')[metric].mean()
                a, b, cc = boot_ci(d.values); mm.append(a); lo.append(b); hi.append(cc)
            ax.plot(vals, mm, color=c, marker='o', ms=4, label=lab); ax.fill_between(vals, lo, hi, color=c, alpha=0.15, lw=0)
        ax.set_xlabel(xlab); ax.set_ylabel('Waiting time (min)')
        if xticks: ax.set_xticks(vals); ax.set_xticklabels(xticks)
        ax.legend(frameon=False, ncol=2); save(fig, f'sens_{fname_tag}_{tag}.pdf')
R = f'{RES}/results'
sweep([0.10, 0.2, 0.3], [f'{R}/normal.csv', f'{R}/sens_noshow_0.20.csv', f'{R}/sens_noshow_0.30.csv'], 'No-show rate', 'noshow')
sweep([0.8, 1.0, 1.2], [f'{R}/sens_duration_x0.8.csv', f'{R}/normal.csv', f'{R}/sens_duration_x1.2.csv'], 'Exam-duration scale factor', 'duration', ['0.8', '1.0', '1.2'])
sweep([0.5, 1.0, 1.5], [f'{R}/sens_arrival_sd_x0.5.csv', f'{R}/normal.csv', f'{R}/sens_arrival_sd_x1.5.csv'], 'Arrival-offset SD scale factor', 'arrivalsd', ['0.5', '1.0', '1.5'])

# forest plot: difference from P2 for every scenario
sv = pd.read_csv(f'{RES}/tables/sensitivity/sensitivity_vs_P2.csv'); sv = sv[sv.metric == 'wwait_mean']
LAB = {'noshow_0.20': 'No-show 0.20', 'noshow_0.30': 'No-show 0.30',
       'duration_x0.8': 'Duration x0.8', 'duration_x1.2': 'Duration x1.2', 'arrival_sd_x0.5': 'Arrival SD x0.5',
       'arrival_sd_x1.5': 'Arrival SD x1.5', 'durations_by_class': 'Durations by class',
       'leave_0.00': 'Absence 0', 'leave_0.20': 'Absence 0.20', 'leave_0.30': 'Absence 0.30', 'spacing_60': 'Reservation spacing 60',
       'spacing_75': 'Reservation spacing 75', 'booking_0.60': '60% of slots booked', 'booking_0.80': '80% of slots booked',
       'addon_1.0ph': 'Add-ons 1/h'}
cfgcol = 'config' if 'config' in sv.columns else 'variant'
sv['scen'] = sv[cfgcol].astype(str).str.replace('normal+', '', regex=False)
order = [k for k in LAB if k in set(sv.scen)]
try:   # retrained agents (event, base state; 5 seeds per scenario; not run for the reservation-spacing scenarios)
    rt = pd.read_csv(f'{RES}/tables/sensitivity_retrained/sensitivity_vs_P2.csv'); rt = rt[(rt.metric == 'wwait_mean') & rt.policy.str.endswith('(seed-avg)')].copy()
    rt['scen'] = rt.config.str.replace('normal+', '', regex=False); rt['policy'] = 'RT'; sv = pd.concat([sv, rt])
except FileNotFoundError:
    pass
fig, axes = plt.subplots(1, 2, figsize=(W2, 3.9), sharey=True)
for ax, pols, title in [(axes[0], [('P6_a1_b1.0', 'P6 (100%,100%)', C['brown'])], 'Reservation vs policy 2'),
                        (axes[1], [('RT', 'RL (event), retrained', C['aqua']), ('RL:normal_base_event (seed-avg)', 'RL (event), zero-shot', C['violet']), ('RL:normal_base_minute (seed-avg)', 'RL (per minute), zero-shot', C['magenta'])], 'RL vs policy 2')]:
    for j, (p, lab, col) in enumerate(pols):
        q = sv[sv.policy == p].set_index('scen').reindex(order)
        yy = np.arange(len(order)) + (j - (len(pols) - 1) / 2) * 0.24
        ax.errorbar(q.diff_mean, yy, xerr=[q.diff_mean - q.ci_lo, q.ci_hi - q.diff_mean], fmt='o', ms=3.5, color=col, lw=1, capsize=0, label=lab)
    ax.axvline(0, color=MUTED, lw=0.8); ax.set_title(title, loc='left'); ax.set_xlabel('Difference from policy 2 (min/patient)')
    ax.legend(frameon=True, framealpha=0.9, edgecolor='none', loc='upper right'); ax.grid(axis='y', visible=False)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels([LAB[k] for k in order]); axes[0].invert_yaxis()
save(fig, 'sens_forest.pdf')

print('done', len(os.listdir(OUT)), 'files')

# ------------------------------------------------------------------ cross-seed analysis of the learned policies
import itertools
cls6 = ['fetal_ontime', 'fetal_late', 'fetal_early', 'nonfetal_ontime', 'nonfetal_late', 'nonfetal_early']
lab6 = ['fetal\non time', 'fetal\nlate', 'fetal\nearly', 'non-fetal\non time', 'non-fetal\nlate', 'non-fetal\nearly']
perf = pd.read_csv(f'{R}/normal.csv').groupby('policy').wwait_mean.mean()
p2w = perf['P2']
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={'width_ratios': [1, 1.25]})
cfgs = [('normal_base_event', 'event, base', C['violet'], 'o'), ('normal_augmented_event', 'event, aug.', C['aqua'], 's'),
        ('normal_base_minute', 'per minute, base', C['magenta'], 'o'), ('normal_augmented_minute', 'per minute, aug.', C['yellow'], 's')]
for g, lab, col, mk in cfgs:
    fs = sorted(f for f in glob.glob(f'{R}/state_compare/{g}_s*.csv') if 'summary' not in f)
    A = [pd.read_csv(f).sort_values(['day', 'minute']).reset_index(drop=True) for f in fs]
    ag = [a.agree.mean() * 100 for a in A]; wt = [perf[f"RL:{g}_s{f.split('_s')[-1][:-4]}"] for f in fs]
    a1.scatter(ag, wt, color=col, marker=mk, s=22, label=lab, edgecolor='white', lw=0.6)
    if g in ('normal_base_event', 'normal_base_minute'):
        acts = np.stack([a[['rl_' + c for c in cls6]].values for a in A])
        dis = [(acts[:, :, i] != acts[0, :, i]).any(0).mean() * 100 for i in range(6)]
        off = -0.2 if 'event' in g else 0.2
        a2.bar(np.arange(6) + off, dis, width=0.38, color=col, label=lab)
a1.axhline(p2w, color=C['orange'], lw=1, ls='--'); a1.text(a1.get_xlim()[0] + 0.2, p2w + 0.01, 'policy 2', color=C['orange'], fontsize=7)
a1.set_xlabel('Agreement with policy 2 (% of decision epochs)'); a1.set_ylabel('Mean weighted wait (min/patient)')
a1.legend(frameon=False, fontsize=6.5, loc='upper right'); a1.set_title('(a) one point per training seed', loc='left')
a2.set_xticks(range(6)); a2.set_xticklabels(lab6, fontsize=6.5); a2.set_ylabel('Epochs where seeds disagree (%)')
a2.legend(frameon=False, fontsize=6.5); a2.grid(axis='x', visible=False); a2.set_title('(b) disagreement among the ten seeds, by class', loc='left')
fig.tight_layout(); save(fig, 'seed_agreement.pdf')
print('seed figure done')

