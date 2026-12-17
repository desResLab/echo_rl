"""Parse the one-week whiteboard dataset, build the sample-selection flow,
apply a single no-show definition, and fit the input distributions.

Usage: python data_prep.py "Whiteboard Data-Training.xlsx" out_dir/
"""
import sys, os, json, re, datetime as dt
import numpy as np, pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture

def to_min(v):
    """Parse a cell into minutes after midnight; None if missing or not a time."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, dt.time):
        return v.hour * 60 + v.minute
    if isinstance(v, dt.datetime):
        return v.hour * 60 + v.minute
    s = str(v).strip()
    m = re.match(r'^(\d{1,2}):(\d{2})', s)      # '8:45/10:42' -> first value
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None

def dur_min(v):
    """Durations are stored as times (hh:mm) meaning elapsed hours:minutes."""
    return to_min(v)

COLS = {  # canonical name -> list of possible header spellings
    'fetal': ['fetal (yes/no)'],
    'exp_checkin': ['expected check-in/arrival time'],
    'act_checkin': ['actual check in/arival time'],
    'vitals_in': ['vitals in'],
    'echo_sched': ['echo scheduled time'],
    'echo_in': ['echo time in'],
    'echo_out': ['echo time out', 'echo time in .1'],
    'echo_dur': ['echo duration'],
    'ekg_in': ['ekg in'],
    'clinic_in': ['patient in clinic room'],
}

def load(path):
    xl = pd.ExcelFile(path)
    rows = []
    for sh in xl.sheet_names:
        if 'General' in sh:
            continue
        d = pd.read_excel(xl, sh)
        d.columns = [str(c).strip() for c in d.columns]
        for _, r in d.iterrows():
            rec = {'day': sh, 'pt': int(r['pt'])}
            for k, names in COLS.items():
                val = None
                for n in names:
                    if n in d.columns:
                        val = r[n]; break
                rec[k] = val
            rows.append(rec)
    df = pd.DataFrame(rows)
    df['is_fetal'] = df['fetal'].astype(str).str.upper().str.startswith('Y')
    # raw state of the check-in cell: 'time', 'empty' or 'X' (X = marked as not recorded / not applicable)
    df['checkin_cell'] = df['act_checkin'].map(
        lambda v: 'empty' if v is None or (isinstance(v, float) and np.isnan(v))
        else ('time' if to_min(v) is not None else 'X'))
    for k in ['exp_checkin', 'act_checkin', 'vitals_in', 'echo_sched', 'echo_in', 'echo_out', 'echo_dur', 'ekg_in', 'clinic_in']:
        df[k + '_m'] = df[k].map(to_min)
    return df

def build(df):
    flow = {'records': len(df)}
    # echo appointments: the scheduled-echo cell holds a time (empty = clinic/EKG only; 'X' = no echo planned)
    echo = df[df['echo_sched_m'].notna()].copy()
    flow['with_echo_appointment'] = len(echo)
    flow['no_echo_appointment (empty or X)'] = len(df) - len(echo)
    downstream = ['act_checkin_m', 'vitals_in_m', 'echo_in_m', 'ekg_in_m', 'clinic_in_m']
    echo['any_downstream'] = echo[downstream].notna().any(axis=1)
    # no-show: check-in cell empty; indeterminate: check-in marked 'X'
    # and no other timestamp at all -> cannot tell absence from missing record -> excluded
    echo['noshow'] = echo['checkin_cell'].eq('empty') & ~echo['any_downstream']
    echo['indeterminate'] = echo['checkin_cell'].eq('X') & ~echo['any_downstream']
    flow['echo_indeterminate (excluded)'] = int(echo['indeterminate'].sum())
    echo = echo[~echo['indeterminate']]
    flow['echo_noshow (check-in empty, no timestamp)'] = int(echo['noshow'].sum())
    shown = echo[~echo['noshow']]
    flow['echo_attended'] = len(shown)
    # arrival offset relative to the expected check-in time and to the echo slot
    arr = shown[shown['act_checkin_m'].notna() & shown['exp_checkin_m'].notna()].copy()
    arr['off_checkin'] = arr['act_checkin_m'] - arr['exp_checkin_m']
    arr['off_echo'] = arr['act_checkin_m'] - arr['echo_sched_m']
    flow['arrival_sample (attended, both check-in times present)'] = len(arr)
    du = shown[shown['echo_in_m'].notna() & shown['echo_out_m'].notna()].copy()
    du['dur'] = du['echo_out_m'] - du['echo_in_m']
    du = du[du['dur'] > 0]
    flow['duration_sample (attended, echo in and out present, positive)'] = len(du)
    return echo, arr, du, flow

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]

TRIM = 90   # arrival offsets beyond +-90 min (1 record: +127) are treated as data-entry outliers

def fit_gmm(x, seed=0):
    x = np.asarray(x, float); x = x[np.abs(x) <= TRIM]
    g = GaussianMixture(2, random_state=seed, n_init=5, reg_covar=1.0).fit(x.reshape(-1, 1))
    o = np.argsort(g.means_.ravel())
    return {'w': g.weights_[o].tolist(), 'mu': g.means_.ravel()[o].tolist(),
            'sd': np.sqrt(g.covariances_.ravel()[o]).tolist()}

def fit_tgamma(x, lo=15, hi=150):
    x = np.asarray(x, float); x = x[(x >= lo) & (x <= hi)]
    def nll(p):
        k, th = np.exp(p)
        z = stats.gamma.cdf(hi, k, scale=th) - stats.gamma.cdf(lo, k, scale=th)
        return -(stats.gamma.logpdf(x, k, scale=th).sum() - len(x) * np.log(z))
    from scipy.optimize import minimize
    r = minimize(nll, np.log([6.0, 8.0]), method='Nelder-Mead')
    k, th = np.exp(r.x)
    return {'k': float(k), 'theta': float(th), 'lo': lo, 'hi': hi, 'n': int(len(x))}

def fit_tgamma_shared_k(xf, xn, lo=15, hi=150):
    """Truncated gamma with one shape k for both classes and class-specific scales (main duration model)."""
    xf = np.asarray(xf, float); xf = xf[(xf >= lo) & (xf <= hi)]
    xn = np.asarray(xn, float); xn = xn[(xn >= lo) & (xn <= hi)]
    def ll(x, k, th):
        z = stats.gamma.cdf(hi, k, scale=th) - stats.gamma.cdf(lo, k, scale=th)
        return stats.gamma.logpdf(x, k, scale=th).sum() - len(x) * np.log(z)
    from scipy.optimize import minimize
    r = minimize(lambda p: -(ll(xf, np.exp(p[0]), np.exp(p[1])) + ll(xn, np.exp(p[0]), np.exp(p[2]))),
                 np.log([6.0, 8.0, 7.0]), method='Nelder-Mead', options={'maxiter': 20000, 'xatol': 1e-8, 'fatol': 1e-10})
    k, tf, tn = np.exp(r.x)
    return {'k': float(k), 'theta_fetal': float(tf), 'theta_nonfetal': float(tn), 'lo': lo, 'hi': hi,
            'n_fetal': int(len(xf)), 'n_nonfetal': int(len(xn)), 'loglik': float(-r.fun)}

# ---------------------------------------------------------------------------
# Model inputs (main model): fitted by minimising the KL divergence
# from a Gaussian kernel density estimate of the data to the parametric model.
# ---------------------------------------------------------------------------
_trap = getattr(np, "trapezoid", None) or np.trapz
GRID_ARR = (-75, 100)    # minutes, grid on which KDE and mixture are compared
GRID_DUR = (0, 200)

def _kde_on_grid(x, lo, hi, n=2000):
    g = np.linspace(lo, hi, n)
    f = stats.gaussian_kde(np.asarray(x, float))(g)
    return g, f / _trap(f, g)

def fit_gmm_kl(x, inits=None):
    """Two-component Gaussian mixture minimising KL(KDE || mixture) (arrival model)."""
    from scipy.optimize import minimize
    g, f = _kde_on_grid(x, *GRID_ARR)
    def kl(p):
        w = 1 / (1 + np.exp(-p[0])); s1, s2 = np.exp(p[3]), np.exp(p[4])
        q = w * stats.norm.pdf(g, p[1], s1) + (1 - w) * stats.norm.pdf(g, p[2], s2) + 1e-300
        return _trap(f * np.log((f + 1e-300) / q), g)
    inits = inits or [[1.3, 9, 20, np.log(11), np.log(28)], [1, 8, 22, np.log(9), np.log(25)],
                      [0.5, 5, 15, np.log(10), np.log(20)]]
    best = None
    for p0 in inits:
        r = minimize(kl, p0, method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000, maxfev=40000))
        if best is None or r.fun < best.fun:
            best = r
    p = best.x; w = 1 / (1 + np.exp(-p[0]))
    comps = sorted([(w, p[1], np.exp(p[3])), (1 - w, p[2], np.exp(p[4]))], key=lambda c: -c[0])
    return {'w': [float(c[0]) for c in comps], 'mu': [float(c[1]) for c in comps],
            'sd': [float(c[2]) for c in comps], 'kl': float(best.fun), 'n': int(len(x))}

def fit_tgamma_kl(x, lo=15, hi=150):
    """Truncated gamma on [lo, hi] minimising KL(KDE || model) (duration model)."""
    from scipy.optimize import minimize
    g, f = _kde_on_grid(x, *GRID_DUR)
    def kl(p):
        k, th = np.exp(p)
        z = stats.gamma.cdf(hi, k, scale=th) - stats.gamma.cdf(lo, k, scale=th)
        q = np.where((g >= lo) & (g <= hi), stats.gamma.pdf(g, k, scale=th) / z, 0) + 1e-300
        return _trap(f * np.log((f + 1e-300) / q), g)
    r = minimize(kl, np.log([6, 8]), method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-8, maxiter=10000))
    k, th = np.exp(r.x)
    return {'k': float(k), 'theta': float(th), 'lo': lo, 'hi': hi, 'n': int(len(x))}

def input_samples(df):
    """Samples of the model inputs: no-show = echo appointment (time or 'X' in the scheduled-echo cell)
    without an echo start time; arrival delay = echo start - scheduled echo time; duration = recorded
    'echo duration' column."""
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return 'empty'
        return 'time' if to_min(v) is not None else 'X'
    sched = df['echo_sched'].map(cell)
    base = df[sched.ne('empty')]
    ns = base['echo_in'].map(cell).eq('empty')
    d = df[df.echo_in_m.notna() & df.echo_sched_m.notna()]
    delay = (d.echo_in_m - d.echo_sched_m).values.astype(float)
    du = df[df.echo_dur_m.notna() & (df.echo_dur_m > 0)]
    return {'noshow_n': int(len(base)), 'noshow_k': int(ns.sum()),
            'noshow_fetal': [int(ns[base.is_fetal].sum()), int(base.is_fetal.sum())],
            'noshow_nonfetal': [int(ns[~base.is_fetal].sum()), int((~base.is_fetal).sum())],
            'delay': delay, 'dur': du.echo_dur_m.values.astype(float),
            'dur_fetal': du[du.is_fetal].echo_dur_m.values.astype(float),
            'dur_nonfetal': du[~du.is_fetal].echo_dur_m.values.astype(float)}

def main(path, out):
    os.makedirs(out, exist_ok=True)
    df = load(path)
    echo, arr, du, flow = build(df)
    res = {'flow': flow}
    n, k = len(echo), int(echo['noshow'].sum())
    res['noshow'] = {'n': n, 'k': k, 'rate': k / n, 'wilson95': wilson(k, n),
                     'fetal': {'n': int(echo.is_fetal.sum()), 'k': int(echo[echo.is_fetal].noshow.sum())},
                     'nonfetal': {'n': int((~echo.is_fetal).sum()), 'k': int(echo[~echo.is_fetal].noshow.sum())}}
    for ref in ['off_checkin', 'off_echo']:
        x = arr[ref].values
        res['arrival_' + ref] = {'n': len(x), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)),
                                'q': np.percentile(x, [5, 25, 50, 75, 95]).tolist(), 'gmm': fit_gmm(x)}
    res['arrival_by_class'] = {c: {'n': int(len(g)), 'mean_off_checkin': float(g.off_checkin.mean())}
                               for c, g in arr.groupby(arr.is_fetal.map({True: 'fetal', False: 'nonfetal'}))}
    res['duration'] = {'n': len(du), 'mean': float(du.dur.mean()), 'sd': float(du.dur.std(ddof=1)),
                       'p_le_60': float((du.dur <= 60).mean()),
                       'all': fit_tgamma(du.dur),
                       'fetal': fit_tgamma(du[du.is_fetal].dur),
                       'nonfetal': fit_tgamma(du[~du.is_fetal].dur)}
    res['duration']['shared_k'] = fit_tgamma_shared_k(du[du.is_fetal].dur, du[~du.is_fetal].dur)
    res['duration']['mannwhitney_p'] = float(stats.mannwhitneyu(du[du.is_fetal].dur, du[~du.is_fetal].dur).pvalue)
    df_ = du[du.is_fetal].dur.values; dn_ = du[~du.is_fetal].dur.values
    # model inputs (main model)
    o = input_samples(df)
    res['inputs'] = {'noshow': {'n': o['noshow_n'], 'k': o['noshow_k'], 'rate': o['noshow_k'] / o['noshow_n'],
                                  'fetal': o['noshow_fetal'], 'nonfetal': o['noshow_nonfetal'], 'model_rate': 0.10},
                       'arrival': fit_gmm_kl(o['delay']), 'duration': fit_tgamma_kl(o['dur']),
                       'duration_fetal': fit_tgamma_kl(o['dur_fetal']),
                       'duration_nonfetal': fit_tgamma_kl(o['dur_nonfetal'])}
    # input bootstrap (uncertainty propagation), with the same fitting method: resample the 80 arrival
    # delays and the 72 durations with replacement and refit by KL; no-show count ~ Binomial(117, 0.10)
    rng = np.random.default_rng(2026)
    a0 = res['inputs']['arrival']
    init = [[np.log(a0['w'][0] / a0['w'][1]), a0['mu'][0], a0['mu'][1], np.log(a0['sd'][0]), np.log(a0['sd'][1])]]
    boot = []
    for b in range(int(os.environ.get('BOOT_FITS', 200))):
        xa = rng.choice(o['delay'], len(o['delay']), replace=True)
        xd = rng.choice(o['dur'], len(o['dur']), replace=True)
        kb = rng.binomial(o['noshow_n'], 0.10)
        boot.append({'arrival_gmm': fit_gmm_kl(xa, inits=init), 'duration': fit_tgamma_kl(xd),
                     'noshow': kb / o['noshow_n']})
    json.dump(res, open(os.path.join(out, 'data_summary.json'), 'w'), indent=2)
    json.dump(boot, open(os.path.join(out, 'input_bootstrap.json'), 'w'))
    echo.to_csv(os.path.join(out, 'echo_records_clean.csv'), index=False)
    print(json.dumps(res, indent=2))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
