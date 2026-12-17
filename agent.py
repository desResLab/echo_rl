"""Dueling Double DQN with full action masking and prioritized replay.
Sum-tree prioritized replay (O(log N) sampling),
observation normalization, cached action masks, explicit RNGs, SMDP-ready targets.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from echo_env import valid_actions, N_ACTIONS

HP = dict(GAMMA=0.99, LEARNING_RATE=1e-3, LEARNING_RATE_MIN=1e-5, MEMORY_SIZE=100_000, BATCH_SIZE=64,
          EXPLORATION_MAX=1.0, EXPLORATION_MIN=0.01, EXPLORATION_DECAY=0.9995, GRADIENT_CLIP=1.0,
          MAX_PRIORITY=10.0, MIN_PRIORITY=0.01, TAU=0.005, PER_ALPHA=0.6, PER_BETA=0.4,
          PER_BETA_INC=1e-4, PER_EPS=1e-6, LR_PATIENCE=500, LR_FACTOR=0.95, DROPOUT=0.2, HIDDEN=128)

_MASK = {}

def action_mask(counts):
    m = _MASK.get(counts)
    if m is None:
        m = np.zeros(N_ACTIONS, bool)
        m[list(valid_actions(counts))] = True
        _MASK[counts] = m
    return m


class DuelingDQN(nn.Module):
    def __init__(self, obs_dim, hp=HP):
        super().__init__()
        H = hp['HIDDEN']
        self.features = nn.Sequential(
            nn.Linear(obs_dim, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(hp['DROPOUT']),
            nn.Linear(H, H), nn.LayerNorm(H), nn.ReLU(), nn.Dropout(hp['DROPOUT']))
        self.value_stream = nn.Sequential(nn.Linear(H, 64), nn.ReLU(), nn.Linear(64, 1))
        self.advantage_stream = nn.Sequential(nn.Linear(H, 64), nn.ReLU(), nn.Linear(64, N_ACTIONS))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            nn.init.zeros_(m.bias)

    def forward(self, x):
        f = self.features(x)
        v, a = self.value_stream(f), self.advantage_stream(f)
        return v + (a - a.mean(dim=1, keepdim=True))


class SumTree:
    """Sum tree + max tree over priorities^alpha; sampling identical in distribution to
    np.random.choice(p=prio^alpha / sum)."""
    def __init__(self, cap):
        self.cap = cap
        self.sum = np.zeros(2 * cap)
        self.max = np.zeros(2 * cap)

    def set(self, i, v):
        j = i + self.cap
        self.sum[j] = v; self.max[j] = v
        j //= 2
        while j >= 1:
            self.sum[j] = self.sum[2 * j] + self.sum[2 * j + 1]
            self.max[j] = max(self.max[2 * j], self.max[2 * j + 1])
            j //= 2

    def find(self, u):
        j = 1
        while j < self.cap:
            if u <= self.sum[2 * j]:
                j = 2 * j
            else:
                u -= self.sum[2 * j]; j = 2 * j + 1
        return j - self.cap


class PrioritizedReplay:
    def __init__(self, obs_dim, rng, hp=HP):
        self.hp, self.rng = hp, rng
        cap = 1
        while cap < hp['MEMORY_SIZE']:
            cap *= 2
        self.cap_pow2, self.cap = cap, hp['MEMORY_SIZE']
        self.tree = SumTree(cap)
        self.raw = np.zeros(cap)                        # raw priorities (before ^alpha)
        self.s = np.zeros((self.cap, obs_dim), np.float32)
        self.s2 = np.zeros((self.cap, obs_dim), np.float32)
        self.a = np.zeros(self.cap, np.int64)
        self.r = np.zeros(self.cap, np.float32)
        self.disc = np.zeros(self.cap, np.float32)      # gamma^k (0 if terminal)
        self.mask2 = np.zeros((self.cap, N_ACTIONS), bool)
        self.n, self.ptr, self.beta = 0, 0, hp['PER_BETA']
        self.max_raw = 1.0

    def add(self, s, a, r, s2, disc, mask2):
        i = self.ptr
        p = min(self.max_raw if self.n else 1.0, self.hp['MAX_PRIORITY'])
        self.s[i], self.a[i], self.r[i], self.s2[i], self.disc[i], self.mask2[i] = s, a, r, s2, disc, mask2
        self._setp(i, p)
        self.ptr = (self.ptr + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def _setp(self, i, p):
        self.raw[i] = p
        self.tree.set(i, (p + self.hp['PER_EPS']) ** self.hp['PER_ALPHA'])

    def sample(self, B):
        total = self.tree.sum[1]
        idx = np.array([self.tree.find(u) for u in self.rng.random(B) * total])
        idx = np.minimum(idx, self.n - 1)
        prob = np.array([self.tree.sum[i + self.cap_pow2] for i in idx]) / total
        w = (self.n * prob) ** (-self.beta)
        return idx, w / w.max()

    def update(self, idx, err):
        hp = self.hp
        for i, e in zip(idx, err):
            p = min(max(float(e) + hp['PER_EPS'], hp['MIN_PRIORITY']), hp['MAX_PRIORITY'])
            self._setp(i, p)
        # running max of current raw priorities
        self.max_raw = float(self.tree.max[1]) ** (1 / hp['PER_ALPHA']) - hp['PER_EPS'] if self.n else 1.0
        self.beta = min(1.0, self.beta + hp['PER_BETA_INC'])


class Agent:
    def __init__(self, obs_dim, obs_scale, seed, device, hp=HP):
        self.hp, self.device = hp, device
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.scale = np.asarray(obs_scale, np.float32)
        self.net = DuelingDQN(obs_dim, hp).to(device)
        self.tgt = DuelingDQN(obs_dim, hp).to(device)
        self.tgt.load_state_dict(self.net.state_dict()); self.tgt.eval()
        self.opt = optim.Adam(self.net.parameters(), lr=hp['LEARNING_RATE'])
        self.sched = optim.lr_scheduler.ReduceLROnPlateau(self.opt, mode='min', factor=hp['LR_FACTOR'],
                                                          patience=hp['LR_PATIENCE'], min_lr=hp['LEARNING_RATE_MIN'])
        self.loss_fn = nn.SmoothL1Loss(reduction='none')
        self.mem = PrioritizedReplay(obs_dim, self.rng, hp)
        self.eps = hp['EXPLORATION_MAX']

    def norm(self, obs):
        return obs / self.scale

    def act(self, obs, counts, greedy=False):
        va = valid_actions(counts)
        if not greedy and self.rng.random() < self.eps:
            return va[int(self.rng.integers(len(va)))]
        if len(va) == 1:
            return va[0]
        with torch.no_grad():
            self.net.eval()
            q = self.net(torch.as_tensor(self.norm(obs)[None], device=self.device)).cpu().numpy()[0]
            self.net.train()
        return va[int(np.argmax(q[list(va)]))]

    def remember(self, obs, a, r, obs2, counts2, disc):
        self.mem.add(self.norm(obs), a, r, self.norm(obs2), disc, action_mask(counts2))

    def optimize(self):
        hp, dev = self.hp, self.device
        idx, w = self.mem.sample(hp['BATCH_SIZE'])
        s = torch.as_tensor(self.mem.s[idx], device=dev)
        s2 = torch.as_tensor(self.mem.s2[idx], device=dev)
        a = torch.as_tensor(self.mem.a[idx], device=dev)
        r = torch.as_tensor(self.mem.r[idx], device=dev)
        disc = torch.as_tensor(self.mem.disc[idx], device=dev)
        m2 = torch.as_tensor(self.mem.mask2[idx], device=dev)
        w = torch.as_tensor(w, dtype=torch.float32, device=dev)
        q = self.net(s).gather(1, a[:, None])
        with torch.no_grad():
            qn = self.net(s2).masked_fill(~m2, -np.inf)       # Double DQN, masked (policy net)
            a2 = qn.argmax(1, keepdim=True)
            target = r[:, None] + disc[:, None] * self.tgt(s2).gather(1, a2)
        td = q - target
        loss = (w[:, None] * self.loss_fn(q, target)).mean()
        self.opt.zero_grad()
        self.mem.update(idx, td.abs().detach().cpu().numpy().ravel())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), hp['GRADIENT_CLIP'])
        self.opt.step()
        self.sched.step(loss.item())
        with torch.no_grad():
            for tp, pp in zip(self.tgt.parameters(), self.net.parameters()):
                tp.mul_(1 - hp['TAU']).add_(hp['TAU'] * pp)
        return loss.item()
