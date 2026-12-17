"""Data and model-input figures of the paper (arrival delay, arrival dynamics, resources, no-show).
Usage: python orig_style_figs.py OUT_DIR  (run from anywhere; imports the simulator from ../)"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from config import make_config, SEED_TEST
from echo_env import EchoEnv

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'Computer Modern Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'axes.unicode_minus': False,
                     'pdf.fonttype': 42})
BLUE, ORANGE, SKY, YELLOW, VIOLET, PINK = '#257de0', '#f47230', '#17becf', '#f2a600', '#6a4ce2', '#ee7fac'
TICKS = np.arange(0, 661, 60)
def hours(ax):
    ax.set_xticks(TICKS); ax.set_xticklabels([f'{8 + t // 60:02d}:00' for t in TICKS], rotation=45, fontsize=12)
    ax.set_xlim(0, 660); ax.set_xlabel('Time', fontsize=14); ax.tick_params(axis='y', labelsize=12); ax.grid(True, alpha=0.5)

cfg = make_config('normal')

# Fig 3a: arrival delay distribution (model mixture), early / on-time / late shading
w, mu, sd = cfg['arrival']['w'], cfg['arrival']['mu'], cfg['arrival']['sd']
x = np.linspace(-70, 150, 1000); y = sum(wi * stats.norm.pdf(x, m, s) for wi, m, s in zip(w, mu, sd))
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for lo, hi, c, lab in [(-70, -10, SKY, r'Early Arrival($\leq -10$ min)'), (-10, 10, YELLOW, r'On time Arrival($-10$ to $10$ min)'),
                       (10, 150, VIOLET, r'Late Arrival($\geq 10$ min)')]:
    m = (x >= lo) & (x <= hi); ax.fill_between(x[m], 0, y[m], color=c, alpha=0.3, lw=0, label=lab)
for v in (-10, 0, 10): ax.axvline(v, color=BLUE, ls='--', lw=1.5)
ax.set_xlabel('Delay (minutes)', fontsize=14); ax.set_ylabel('Density', fontsize=14); ax.set_xlim(-75, 150)
ax.legend(fontsize=9, frameon=True); ax.tick_params(labelsize=12)
fig.tight_layout(); fig.savefig(f'{OUT}/delay.pdf'); plt.close(fig)

# Fig 3b: arrivals over one simulated day of the normal setting (current template; first test day with an early arrival)
env = EchoEnv(cfg)
for i in range(50):
    env.reset(SEED_TEST + i); pts = env.day_export()['patients']
    if any(p['category'] == 'early' for p in pts): break
t = np.arange(0, 661)
def cum(sel): a = np.array([p['arrival'] for p in pts if sel(p)]); return (a[:, None] <= t).sum(0) if len(a) else 0 * t
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for sel, lab, c, ls in [(lambda p: p['category'] == 'ontime', 'on-time arrivals', BLUE, '-'),
                        (lambda p: p['category'] == 'late', 'late arrivals', ORANGE, '-'),
                        (lambda p: p['category'] == 'early', 'early arrivals', SKY, '-'),
                        (lambda p: p['fetal'], 'fetal arrivals', VIOLET, '-.'),
                        (lambda p: not p['fetal'], 'non-fetal arrivals', PINK, '-.')]:
    ax.step(t, cum(sel), where='post', color=c, ls=ls, lw=1.6, label=lab)
hours(ax); ax.set_ylabel('Cumulative number of arrivals', fontsize=14); ax.legend(fontsize=10, loc='upper left')
fig.tight_layout(); fig.savefig(f'{OUT}/Patient dynamic.pdf'); plt.close(fig)
print('3b day:', len(pts), 'arrivals,', sum(p['fetal'] for p in pts), 'fetal;',
      {k: sum(p['category'] == k for p in pts) for k in ('early', 'ontime', 'late')})

# Fig 4b: echo resources (normal setting)
fig, ax = plt.subplots(figsize=(6.4, 4.8))
for v, lab, c in [(cfg['fetal_rooms'], 'Available Fetal Rooms', BLUE), (cfg['fetal_sonographers'], 'Available Fetal Sonographers', VIOLET),
                  (cfg['nonfetal_rooms'], 'Available Nonfetal Rooms', ORANGE), (cfg['nonfetal_sonographers'], 'Available Nonfetal Sonographers', YELLOW)]:
    ax.plot([0, 660], [v, v], color=c, lw=2, label=lab)
hours(ax); ax.set_ylim(0, 8.6); ax.set_yticks(range(0, 8)); ax.set_ylabel('Count', fontsize=14); ax.legend(fontsize=10, loc='upper center', ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(f'{OUT}/echo resources.pdf'); plt.close(fig)
print('4b:', cfg['fetal_rooms'], cfg['fetal_sonographers'], cfg['nonfetal_rooms'], cfg['nonfetal_sonographers'])

# Appendix: absence-rate pie charts (check-in definition, 3/30 and 10/80)
plt.rcParams['pdf.use14corefonts'] = True
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
for ax, (lab, k, n) in zip(axs, [('Fetal Patients', 3, 30), ('Non-Fetal Patients', 10, 80)]):
    ax.pie([n - k, k], labels=['Attended', 'Absent'], autopct='%1.1f%%', startangle=90, counterclock=True,
           colors=['lightskyblue', 'sandybrown'], wedgeprops=dict(alpha=0.8), textprops=dict(fontsize=13))
    ax.set_title(f'{lab}\n(n={n})', fontsize=14); ax.axis('equal')
fig.suptitle('Patient Absence Rate Analysis', fontsize=16, fontweight='bold')
fig.savefig(f'{OUT}/absence_rate.pdf'); plt.close(fig)
