"""All simulation settings in one place.

A config is a plain dict. `make_config(name)` returns the named setting;
`SENSITIVITY` lists the variants evaluated in the robustness analysis.
Every run saves the exact config it used next to its outputs.
"""
import copy

# ---------------------------------------------------------------------------
# Base setting (normal resources)
# ---------------------------------------------------------------------------
BASE = {
    'name': 'normal',
    # clock (minutes after 08:00)
    'open': 0, 'close': 540, 'horizon': 660,          # 08:00, 17:00, 19:00
    # resources
    'fetal_rooms': 1, 'nonfetal_rooms': 6,
    'fetal_sonographers': 4, 'nonfetal_sonographers': 2,
    'leave_rate': 0.10,                                # per non-anchor sonographer
    # Fixed rests as on the General Info sheet: every working sonographer takes two 15-min breaks and one
    # 30-min lunch, always in full; idle time does not count. Staggered due times (fixed order, fetal-capable
    # / other alternating): morning break from 09:30 every 15 min, lunch from 11:00 every 30 min, afternoon
    # break from 14:00 every 15 min. An idle sonographer goes at once, a busy one when the current exam ends.
    'breaks': {'am': 90, 'pm': 360, 'gap': 15, 'len': 15},
    'lunch': {'start': 180, 'gap': 30, 'len': 30},
    # demand
    # fixed 36-slot daily template: fetal on the half hour 08:30-14:30 (all 30 fetal appointments of the
    # observed week were at these times), non-fetal slots of the 38-slot template
    'template': 'lpch36',
    'fetal_enabled': True,
    # No-show: a common rate of 10 % for fetal and non-fetal patients.
    'noshow': 0.10,
    # Arrival: echo start minus scheduled echo time (n = 80), two-component Gaussian mixture fitted by
    # minimising KL(KDE || mixture); the offset is added to the scheduled echo time.
    'arrival': {'kind': 'gmm', 'w': [0.79, 0.21], 'mu': [9.12, 20.14], 'sd': [11.02, 27.98],
                'reference_lead': 0,                   # offset is added to (slot - reference_lead)
                'sd_scale': 1.0},
    # Duration: one truncated gamma on [15, 150] min for both classes, fitted to the recorded 'echo duration'
    # (n = 72) by minimising KL(KDE || model). Class-specific fits (same method) are the
    # 'durations_by_class' sensitivity variant.
    'duration': {'all': {'k': 6.1151, 'theta': 8.2967, 'lo': 15, 'hi': 150},
                 'fetal': None, 'nonfetal': None,
                 'scale': 1.0},
    'addon_rate_per_hour': 0.0,                        # unscheduled non-fetal add-ons, 08:00-16:00
    'booking_rate': 1.0,                               # share of template slots booked (1.0 = fully booked day)
    'ontime_window': 10,
    # reservation policies (5/6): minimum spacing between reserved slots
    'reservation_spacing': 40,
    # reward (penalty) weights used by the RL agent; reported for all policies
    'reward': {'ontime': 4, 'late': 2, 'idle': 10, 'after_close': 10, 'at_end': 50},
    # evaluation metric weights (weighted waiting time)
    'metric_weight': {'ontime': 2, 'early': 2, 'late': 1},
    'slot_length': 60,                                 # for the on-time-end metric
}

SETTINGS = {}

def _variant(name, **over):
    cfg = copy.deepcopy(BASE)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    cfg['name'] = name
    return cfg

SETTINGS['normal'] = _variant('normal')
# Scarce: 3+1 rooms, 2+1 sonographers. Same reward as the normal setting.
SETTINGS['scarce'] = _variant('scarce', nonfetal_rooms=3, fetal_sonographers=2, nonfetal_sonographers=1)
# Abundant: no resource constraint, so no rests (with 41 sonographers a one-at-a-time schedule is meaningless) and no leave. Same reward as the normal setting.
SETTINGS['abundant'] = _variant('abundant', fetal_rooms=40, nonfetal_rooms=0, fetal_sonographers=40,
                                nonfetal_sonographers=1, leave_rate=0.0, breaks=False, lunch=None)   # same reward as normal

# ---------------------------------------------------------------------------
# Robustness / sensitivity variants (all on normal resources)
# ---------------------------------------------------------------------------
SENSITIVITY = {
    # class-specific truncated gammas (same KL method; fetal n = 18, non-fetal n = 54)
    'durations_by_class': dict(duration={'fetal': {'k': 5.0830, 'theta': 11.1859, 'lo': 15, 'hi': 150},
                                         'nonfetal': {'k': 6.4635, 'theta': 7.5818, 'lo': 15, 'hi': 150}}),
    'noshow_0.20': dict(noshow=0.20),
    'noshow_0.30': dict(noshow=0.30),
    'duration_x0.8': dict(duration={'scale': 0.8}),
    'duration_x1.2': dict(duration={'scale': 1.2}),
    'arrival_sd_x0.5': dict(arrival={'sd_scale': 0.5}),
    'arrival_sd_x1.5': dict(arrival={'sd_scale': 1.5}),
    'leave_0.00': dict(leave_rate=0.0),
    'leave_0.20': dict(leave_rate=0.20),
    'leave_0.30': dict(leave_rate=0.30),
    'spacing_60': dict(reservation_spacing=60),
    'spacing_75': dict(reservation_spacing=75),
    # observed: about 22 echo appointments per day vs 36 template slots (61%)
    'booking_0.60': dict(booking_rate=0.60),
    'booking_0.80': dict(booking_rate=0.80),
    'addon_1.0ph': dict(addon_rate_per_hour=1.0),
}

def bootstrap_config(base_name, summary, boot):
    """Main configuration with inputs replaced by one bootstrap refit (uncertainty propagation)."""
    cfg = make_config(base_name)
    cfg['arrival'].update({k: boot['arrival_gmm'][k] for k in ('w', 'mu', 'sd')})
    cfg['duration']['fetal'] = cfg['duration']['nonfetal'] = None   # pooled duration (main model)
    cfg['duration']['all'] = {k: boot['duration'][k] for k in ('k', 'theta', 'lo', 'hi')}
    cfg['noshow'] = boot['noshow']
    return cfg


def apply_overrides(cfg, over):
    """Merge a (possibly nested) dict of parameter overrides into cfg, in place.
    Nested dicts are merged key by key, e.g. {'reward': {'idle': 5}} changes only the idle weight.
    Unknown top-level keys raise an error so that typos do not pass silently."""
    for k, v in over.items():
        if k not in cfg and k != 'name':
            raise KeyError(f'unknown config key {k!r}; valid keys: {sorted(cfg)}')
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            for kk in v:
                if kk not in cfg[k]:
                    raise KeyError(f'unknown key {kk!r} in {k!r}; valid keys: {sorted(cfg[k])}')
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg

def make_config(name, sensitivity=None, refit_summary=None, overrides=None):
    cfg = copy.deepcopy(SETTINGS[name])
    if sensitivity:
        over = SENSITIVITY.get(sensitivity)
        if over is None:
            raise ValueError(f'unknown sensitivity variant {sensitivity}')
        for k, v in over.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
        cfg['name'] = f'{name}+{sensitivity}'
    if overrides:
        apply_overrides(cfg, copy.deepcopy(overrides))
        cfg['name'] = cfg['name'] + '+custom'
    return cfg

# Seed ranges (disjoint): training days, validation days, test days
SEED_TRAIN = 10_000_000      # + run_seed * 1_000_000 + episode
SEED_VAL = 900_000_000       # + i, i < 50
SEED_TEST = 950_000_000      # + i, i < n_test_days
