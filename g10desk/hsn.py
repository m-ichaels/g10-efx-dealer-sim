"""F11 (C11 in full): the Hawkes-Structured Network and PPO of arXiv:2610.16524 (v1), for the desk's quotes.

Decision: at each client request (the paper decides at each arrival) the network sets two residuals of C3's quote for
that request, a markup offset (bp in EURUSD-spread units, times the pair's spread scale) and a multiplier of the
inventory skew; the actions are C11's kind, so F11 compares with C3 as C11 did.

Network (eq. 5 and Section 5.2): channels are the six tiers' buy and sell requests (C = 12); for each channel and each
of p = 2 modes, h_cj(t) = alpha_cj sum over the channel's most recent L = 32 arrivals of exp(-beta_cj (t - tau)), with
(alpha, beta) positive by softplus and learnt end to end. The C p filter outputs and the scalar state feed a two-hidden
-layer tanh MLP (width 32) whose outputs a sigmoid maps onto the actions' ranges; the policy is Gaussian around them
with one learnable log standard deviation; a value MLP of the same shape reads the same filter. Initial filter values
follow the paper's two-mode initialisation for its other configurations, beta = (5.0, 0.3) and alpha = (0.2, 0.4)
per second of desk time scaled by 1/60 (the paper's time unit is not stated; desk requests arrive per minute, not per
unit of a 0.5-long horizon).

PPO (Section 4, p. 4): clip 0.2, GAE lambda 0.95, discount 0.99, entropy coefficient 0.003, value coefficient 0.5,
Adam with learning rate 3e-4, 100 updates of 1024 decisions, minibatch 256, gradient norm clipped at 0.5. Not stated
in the paper and chosen here: 10 epochs per update, advantages normalised per batch, actions clipped to their ranges
after sampling with the log-probability of the unclipped Gaussian draw, rewards (bp x USD m) scaled by 0.01 so that
returns are of order one (the inventory P&L between two requests has a standard deviation of about 30 bp x USD m,
which a value network's linear output reaches only slowly at the paper's learning rate; the optimum is unchanged).

Scalar state (N_SCALAR = 12, in this order): the request's side (+1 the client buys), ln of its size (USD m), its
shadow price under C3's rule (bp, before the action) and its tier's adverse-selection markup mu (bp), both over the
pair's spread scale, the book's 1-hour risk sqrt(q' Sigma q 3600) in thousands of bp x USD m, the time through the
window (0 to 1), and the request's tier one-hot (six tiers).

Action: the markup offset a_0 adds a_0 times the pair's spread scale (bp) to the quote's markup; the multiplier
exp(a_1) scales the request's shadow price (A and B together, as C11's first residual).

The simulator (g10desk/sim2.py, rl_on) evaluates the same network from the flat parameter vector `pack` produces, and
logs for each decision the gaps to the channel's last L arrivals, the scalar state, the action and the cumulative P&L
and risk penalty, from which the training below recomputes features and rewards.
"""
import math

import numpy as np
from numba import njit

C, P, L = 12, 2, 32
N_SCALAR = 12
N_IN = C * P + N_SCALAR
HID = 32
N_ACT = 2
OFFSET_MAX = 1.0                 # bp in EURUSD-spread units: the markup offset lies in [-1, 1]
LOG_SKEW_MAX = float(np.log(3.0))
TIME_SCALE = 60.0                # the paper's initial rates are per unit of its time; here per minute
BETA0 = (5.0 / TIME_SCALE, 0.3 / TIME_SCALE)
ALPHA0 = (0.2, 0.4)

PPO = dict(clip=0.2, gae=0.95, discount=0.99, entropy=0.003, value=0.5, lr=3e-4, updates=100, steps=1024,
           minibatch=256, grad_clip=0.5, epochs=10, reward_scale=0.01)
RISK_SCALE = 1000.0              # the scalar state's 1-hour risk unit, bp x USD m


def layout():
    """Names and shapes of the flat parameter vector, in order."""
    return [("a_raw", (C, P)), ("b_raw", (C, P)),
            ("w1", (N_IN, HID)), ("b1", (HID,)), ("w2", (HID, HID)), ("b2", (HID,)), ("w3", (HID, N_ACT)),
            ("b3", (N_ACT,)), ("log_std", (1,)),
            ("v1", (N_IN, HID)), ("c1", (HID,)), ("v2", (HID, HID)), ("c2", (HID,)), ("v3", (HID, 1)), ("c3", (1,))]


def _softplus_inv(y):
    return np.log(np.expm1(y))


def init_params(seed):
    """Initial parameters: the filter at the paper's initialisation (scaled to desk time), MLPs with Glorot-uniform
    weights and zero biases, log_std -1."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in layout():
        if name == "a_raw":
            out[name] = np.tile(_softplus_inv(np.array(ALPHA0)), (C, 1))
        elif name == "b_raw":
            out[name] = np.tile(_softplus_inv(np.array(BETA0)), (C, 1))
        elif name == "log_std":
            out[name] = np.array([-1.0])
        elif len(shape) == 2:
            lim = np.sqrt(6.0 / (shape[0] + shape[1]))
            out[name] = rng.uniform(-lim, lim, shape)
        else:
            out[name] = np.zeros(shape)
    if "w3" in out:
        out["w3"] *= 0.01                                   # start near C3's rule (zero residuals)
    return out


def pack(params):
    return np.concatenate([np.asarray(params[name], float).ravel() for name, _ in layout()])


def unpack(flat):
    out, i = {}, 0
    for name, shape in layout():
        n = int(np.prod(shape))
        out[name] = flat[i:i + n].reshape(shape)
        i += n
    return out


def n_params():
    return sum(int(np.prod(shape)) for _, shape in layout())


def actions_from_unit(u):
    """Map the sigmoid outputs u in (0, 1)^2 onto (markup offset, log skew multiplier)."""
    u = np.asarray(u, float)
    return np.stack([(2.0 * u[..., 0] - 1.0) * OFFSET_MAX, (2.0 * u[..., 1] - 1.0) * LOG_SKEW_MAX], axis=-1)


# ---- the forward pass in the simulator (numba) -----------------------------------------------------------------------

@njit(cache=True)
def _softplus(x):
    return x + math.log1p(math.exp(-x)) if x > 0.0 else math.log1p(math.exp(x))


@njit(cache=True)
def nb_mean(par, gaps, scalars, out):
    """The policy's mean action (out, 2) for one decision: gaps (C, L) seconds since the channel's last L arrivals (inf
    where absent), scalars (N_SCALAR,), par the flat parameters (layout())."""
    cp = C * P
    a_raw = par[0:cp]
    b_raw = par[cp:2 * cp]
    o = 2 * cp
    x = np.empty(N_IN)
    for c in range(C):
        for j in range(P):
            al = _softplus(a_raw[c * P + j])
            be = _softplus(b_raw[c * P + j])
            s = 0.0
            for l in range(L):
                g = gaps[c, l]
                if g < 1e300:
                    s += math.exp(-be * g)
            x[c * P + j] = al * s
    for i in range(N_SCALAR):
        x[cp + i] = scalars[i]
    w1 = par[o:o + N_IN * HID]
    o += N_IN * HID
    b1 = par[o:o + HID]
    o += HID
    w2 = par[o:o + HID * HID]
    o += HID * HID
    b2 = par[o:o + HID]
    o += HID
    w3 = par[o:o + HID * N_ACT]
    o += HID * N_ACT
    b3 = par[o:o + N_ACT]
    z1 = np.empty(HID)
    for k in range(HID):
        s = b1[k]
        for i in range(N_IN):
            s += x[i] * w1[i * HID + k]
        z1[k] = math.tanh(s)
    z2 = np.empty(HID)
    for k in range(HID):
        s = b2[k]
        for i in range(HID):
            s += z1[i] * w2[i * HID + k]
        z2[k] = math.tanh(s)
    for a in range(N_ACT):
        s = b3[a]
        for i in range(HID):
            s += z2[i] * w3[i * N_ACT + a]
        u = 1.0 / (1.0 + math.exp(-s))
        out[a] = (2.0 * u - 1.0) * (OFFSET_MAX if a == 0 else LOG_SKEW_MAX)


LOG_STD_IDX = 2 * C * P + N_IN * HID + HID + HID * HID + HID + HID * N_ACT + N_ACT


def log_std_of(par):
    return float(par[LOG_STD_IDX])


# ---- training (PyTorch) ----------------------------------------------------------------------------------------------

def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


class Net:
    """The HSN policy and value networks in PyTorch, on the same flat parameters as the simulator."""

    def __init__(self, flat):
        torch = _torch()
        self.torch = torch
        self.p = {name: torch.tensor(val, dtype=torch.float64, requires_grad=True)
                  for name, val in unpack(np.asarray(flat, float)).items()}

    def parameters(self):
        return list(self.p.values())

    def flat(self):
        return np.concatenate([self.p[name].detach().numpy().ravel() for name, _ in layout()])

    def features(self, gaps, scalars):
        """gaps (n, C, L) seconds since each of the channel's last L arrivals (inf when absent), scalars (n, N_SCALAR)."""
        t = self.torch
        alpha = t.nn.functional.softplus(self.p["a_raw"])
        beta = t.nn.functional.softplus(self.p["b_raw"])
        g = t.as_tensor(gaps, dtype=t.float64)
        g = t.where(t.isfinite(g), g, t.full_like(g, 1e300))
        h = (t.exp(-beta[None, :, :, None] * g[:, :, None, :]).sum(-1)) * alpha[None]      # (n, C, P)
        return t.cat([h.reshape(h.shape[0], -1), t.as_tensor(scalars, dtype=t.float64)], dim=1)

    def policy(self, x):
        t, p = self.torch, self.p
        z = t.tanh(x @ p["w1"] + p["b1"])
        z = t.tanh(z @ p["w2"] + p["b2"])
        u = t.sigmoid(z @ p["w3"] + p["b3"])
        mean = t.stack([(2 * u[:, 0] - 1) * OFFSET_MAX, (2 * u[:, 1] - 1) * LOG_SKEW_MAX], dim=1)
        return mean, p["log_std"][0]

    def value(self, x):
        t, p = self.torch, self.p
        z = t.tanh(x @ p["v1"] + p["c1"])
        z = t.tanh(z @ p["v2"] + p["c2"])
        return (z @ p["v3"] + p["c3"])[:, 0]


def advantages(rewards, values, last_value, done, discount, lam):
    """GAE over one rollout (arrays in decision order); `done` marks the last decision of each episode."""
    n = rewards.size
    adv = np.zeros(n)
    nxt_v, nxt_a = last_value, 0.0
    for i in range(n - 1, -1, -1):
        if done[i]:
            nxt_v, nxt_a = 0.0, 0.0
        delta = rewards[i] + discount * nxt_v - values[i]
        nxt_a = delta + discount * lam * nxt_a
        adv[i] = nxt_a
        nxt_v = values[i]
    return adv, adv + values


def ppo_update(net, opt, batch, rng, cfg=PPO):
    """One PPO update on a batch dict(gaps, scalars, actions, logp_old, adv, ret)."""
    t = net.torch
    n = batch["actions"].shape[0]
    adv = (batch["adv"] - batch["adv"].mean()) / (batch["adv"].std() + 1e-8)
    for _ in range(cfg["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, cfg["minibatch"]):
            idx = order[s:s + cfg["minibatch"]]
            x = net.features(batch["gaps"][idx], batch["scalars"][idx])
            mean, log_std = net.policy(x)
            act = t.as_tensor(batch["actions"][idx])
            logp = (-0.5 * ((act - mean) / t.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(1)
            ratio = t.exp(logp - t.as_tensor(batch["logp_old"][idx]))
            a = t.as_tensor(adv[idx])
            loss_pi = -t.min(ratio * a, t.clamp(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * a).mean()
            loss_v = ((net.value(x) - t.as_tensor(batch["ret"][idx])) ** 2).mean()
            entropy = (log_std + 0.5 * np.log(2 * np.pi * np.e)) * N_ACT
            loss = loss_pi + cfg["value"] * loss_v - cfg["entropy"] * entropy
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(), cfg["grad_clip"])
            opt.step()
