"""Gymnasium interface to the echo-lab simulator.

The simulator itself is echo_env.EchoEnv; this file only adapts it to the standard Gymnasium API so
that parameters can be changed at construction time and the environment can be used with any
Gymnasium-compatible library. The training pipeline (train.py / run_all.sh) does not depend on it.

    import gymnasium as gym
    import gym_env                                    # registers "EchoLab-v0"

    env = gym.make("EchoLab-v0", setting="scarce", obs_mode="augmented", decision="event",
                   overrides={"noshow": 0.2, "reward": {"idle": 5}})
    obs, info = env.reset(seed=950_000_000)           # the seed is the day: same seed, same day
    mask = info["action_mask"]                        # boolean, shape (729,)
    obs, reward, terminated, truncated, info = env.step(action)
    # at the end of the day: info["metrics"] holds metrics.day_metrics (waiting times, penalty, ...)

Parameters
    setting      'normal' | 'scarce' | 'abundant'
    sensitivity  name of a variant in config.SENSITIVITY (optional)
    overrides    dict merged into the configuration (nested dicts merged key by key; unknown keys raise)
    obs_mode     'base' (13) | 'augmented' (20)
    decision     'minute': one step per minute (661 per day)
                 'event' : one step per decision; minutes where only "do nothing" is valid are skipped.
                           reward = sum_j gamma^j r_j over the skipped minutes, info["discount"] = gamma^k
                           (use it in the bootstrap target instead of a constant gamma)
    gamma        discount used to aggregate rewards in event mode
    normalize    divide observations by the fixed scale used in training (default False)
    invalid_action  'raise' (default): an action outside info["action_mask"] raises ValueError
                    'noop' : it is replaced by action 0 ("do nothing") and info["invalid_action"] = True
                             (for libraries without action masking)

Actions are integers 0..728 (number of fetal / non-fetal on-time / late ... patients to start, see
echo_env.decode_action).
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from config import make_config, SEED_TEST
from echo_env import EchoEnv, valid_actions, N_ACTIONS
from metrics import day_metrics


class EchoLabEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, setting='normal', sensitivity=None, overrides=None, obs_mode='base',
                 decision='minute', gamma=0.99, normalize=False, invalid_action='raise'):
        assert decision in ('minute', 'event') and invalid_action in ('raise', 'noop')
        self.invalid_action = invalid_action
        self.cfg = make_config(setting, sensitivity, overrides=overrides)
        self.sim = EchoEnv(self.cfg, obs_mode)
        self.decision, self.gamma, self.normalize = decision, gamma, normalize
        self.scale = self.sim.obs_scale()
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, np.inf, shape=(self.sim.obs_dim,), dtype=np.float32)
        self._obs = None

    # ------------------------------------------------------------------ helpers
    def _mask(self, obs):
        m = np.zeros(N_ACTIONS, dtype=bool)
        m[list(valid_actions(self.sim.counts(obs)))] = True
        return m

    def _out(self, obs):
        return (obs / self.scale).astype(np.float32) if self.normalize else obs

    def action_masks(self):
        """Valid actions in the current state (name expected by sb3-contrib MaskablePPO)."""
        return self._mask(self._obs)

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        day = seed if seed is not None else int(self.np_random.integers(0, 2**31 - 1))
        reservation = (options or {}).get('reservation')   # e.g. (alpha, beta) for Policies 5/6
        self._obs = self.sim.reset(day, reservation)
        return self._out(self._obs), {'action_mask': self._mask(self._obs), 'day_seed': day, 'minute': 0}

    def step(self, action):
        action, invalid = int(action), False
        if not self._mask(self._obs)[action]:
            if self.invalid_action == 'raise':
                raise ValueError(f'action {action} is not valid in the current state (see info["action_mask"])')
            action, invalid = 0, True
        if self.decision == 'minute':
            obs, r, term = self.sim.rl_step(action)
            reward, k = float(r), 1
        else:
            obs, rewards, term = self.sim.rl_step_event(action)
            k = len(rewards)
            reward = float(sum(self.gamma ** j * x for j, x in enumerate(rewards)))
        self._obs = obs
        info = {'action_mask': self._mask(obs), 'minutes': k, 'discount': self.gamma ** k,
                'minute': int(self.sim.env.now), 'invalid_action': invalid}
        if term:
            info['metrics'] = day_metrics(self.sim)
        return self._out(obs), reward, bool(term), False, info


gym.register(id='EchoLab-v0', entry_point='gym_env:EchoLabEnv')


def test_days(n):
    """Seeds of the n test days used in the paper (disjoint from training and validation days)."""
    return [SEED_TEST + i for i in range(n)]


if __name__ == '__main__':
    # quick demo: random valid actions for one day, then the standard environment checker
    from gymnasium.utils.env_checker import check_env
    env = gym.make('EchoLab-v0', setting='normal', decision='event', overrides={'noshow': 0.2})
    obs, info = env.reset(seed=test_days(1)[0])
    rng = np.random.default_rng(0)
    steps, total = 0, 0.0
    while True:
        a = rng.choice(np.flatnonzero(info['action_mask']))
        obs, r, term, trunc, info = env.step(a)
        steps += 1; total += r
        if term:
            break
    m = info['metrics']
    print(f'{steps} decisions, return {total:.0f}, weighted wait {m["wwait_mean"]:.2f} min, '
          f'served {m["n_served"]}/{m["n_arrived"]}')
    check_env(EchoLabEnv(invalid_action='noop'), skip_render_check=True)
    print('gymnasium env_checker: OK')
