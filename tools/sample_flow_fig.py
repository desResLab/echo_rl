"""Sample-selection flow diagram (Figure 1). Usage: python sample_flow_fig.py OUT_DIR"""
import sys, os, json, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as _m; _m.rcParams['pdf.use14corefonts']=True
import matplotlib.pyplot as plt
from scipy import stats

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 7.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'lines.linewidth': 1.6,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})
INK, MUTED = '#2b2b2b', '#8a8a8a'
C = {'blue': '#257de0', 'orange': '#f47230', 'aqua': '#17becf', 'yellow': '#f2a600',
     'magenta': '#ee7fac', 'green': '#008a17', 'violet': '#6a4ce2', 'red': '#ec4647'}
POL_COL = {'P1': C['blue'], 'P2': C['orange'], 'P3': C['aqua'], 'P4': C['yellow'],
           'RL (event)': C['violet'], 'RL (per minute)': C['magenta'],
           'P5 (100%,100%)': C['green'], 'P6 (100%,100%)': C['red']}
W1, W2 = 3.35, 6.9            # one-column / two-column widths (in)
HOURS = [0, 120, 240, 360, 480, 600]
HLAB = ['8 AM', '10 AM', '12 PM', '2 PM', '4 PM', '6 PM']


def save(fig, name):
    fig.savefig(os.path.join(OUT, name)); plt.close(fig)

# sample-selection flow diagram
fig, ax = plt.subplots(figsize=(W2, 2.7)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(-3, 59)
def box(x, y, t, wdt=30, col='#f3f6fb', ec=C['blue']):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - wdt / 2, y - 3.6), wdt, 7.2, boxstyle='round,pad=0.4,rounding_size=1.2', fc=col, ec=ec, lw=0.9))
    ax.text(x, y, t, ha='center', va='center', fontsize=7.5)
def arrow(x0, y0, x1, y1):
    ax.annotate('', (x1, y1), (x0, y0), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
box(30, 54, '184 patient records (one week)')
box(80, 54, 'Excluded: no echo scheduled\n73 (67 blank, 6 marked X)', wdt=34, col='#f6f6f6', ec=MUTED)
box(30, 41, '111 echo appointments')
box(80, 41, 'Excluded: status undeterminable\n1 (all fields marked X)', wdt=34, col='#f6f6f6', ec=MUTED)
box(30, 28, '110 appointments analysed')
box(80, 28, 'No-show (no check-in recorded)\n13 (11.8%)', wdt=34, col='#fdf0e9', ec=C['orange'])
box(30, 15, '97 attended patients')
box(14, 3, 'Arrival delays: 80\n(exam start recorded)', wdt=26, col='#eef6fc', ec=C['aqua'])
box(46, 3, 'Exam durations: 72\n(recorded duration)', wdt=26, col='#eef6fc', ec=C['aqua'])
for (a, b) in [((30, 50.4), (30, 44.6)), ((30, 37.4), (30, 31.6)), ((30, 24.4), (30, 18.6)),
               ((30, 11.4), (14, 6.6)), ((30, 11.4), (46, 6.6))]:
    arrow(*a, *b)
for y in (54, 41, 28):
    arrow(45, y, 63, y)
save(fig, 'sample_flow.pdf')
