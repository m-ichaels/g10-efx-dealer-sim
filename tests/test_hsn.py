"""F11: the Hawkes-Structured Network and PPO (g10desk/hsn.py)."""
import numpy as np

from g10desk import hsn


def _inputs(rng, n):
    gaps = rng.exponential(120.0, (n, hsn.C, hsn.L)).cumsum(axis=2)
    gaps[rng.uniform(size=gaps.shape) < 0.2] = np.inf                   # channels with fewer than L arrivals
    scalars = rng.normal(size=(n, hsn.N_SCALAR))
    return gaps, scalars


def test_the_simulators_forward_pass_is_the_training_networks():
    rng = np.random.default_rng(0)
    par = hsn.pack(hsn.init_params(1)) + rng.normal(0, 0.3, hsn.n_params())
    assert np.array_equal(hsn.pack(hsn.unpack(par)), par)
    gaps, scalars = _inputs(rng, 20)
    net = hsn.Net(par)
    mean, log_std = net.policy(net.features(gaps, scalars))
    out = np.zeros(2)
    for i in range(20):
        hsn.nb_mean(par, gaps[i], scalars[i], out)
        assert np.allclose(out, mean[i].detach().numpy(), rtol=1e-12, atol=1e-14)
    assert hsn.log_std_of(par) == float(log_std.detach())


def test_the_initial_policy_is_close_to_the_control_rule():
    rng = np.random.default_rng(1)
    par = hsn.pack(hsn.init_params(2))
    gaps, scalars = _inputs(rng, 50)
    out = np.zeros(2)
    for i in range(50):
        hsn.nb_mean(par, gaps[i], scalars[i], out)
        assert abs(out[0]) < 0.05 * hsn.OFFSET_MAX and abs(out[1]) < 0.05 * hsn.LOG_SKEW_MAX


def test_generalised_advantages_on_a_hand_case():
    r = np.array([1.0, 0.0, 2.0])
    v = np.array([0.5, 0.2, 1.0])
    adv, ret = hsn.advantages(r, v, last_value=0.7, done=np.array([False, False, True]), discount=0.9, lam=0.5)
    d2 = 2.0 - 1.0                                                       # last step of the episode: no bootstrap
    d1 = 0.0 + 0.9 * 1.0 - 0.2
    d0 = 1.0 + 0.9 * 0.2 - 0.5
    a2, a1 = d2, d1 + 0.45 * d2
    assert np.allclose(adv, [d0 + 0.45 * a1, a1, a2]) and np.allclose(ret, adv + v)


def test_a_ppo_update_moves_the_policy_towards_rewarded_actions():
    torch = hsn._torch()
    rng = np.random.default_rng(3)
    par = hsn.pack(hsn.init_params(4))
    net = hsn.Net(par)
    gaps, scalars = _inputs(rng, 512)
    with torch.no_grad():
        mean, log_std = net.policy(net.features(gaps, scalars))
    act = mean.numpy() + np.exp(float(log_std)) * rng.standard_normal((512, 2))
    logp = (-0.5 * ((act - mean.numpy()) / np.exp(float(log_std))) ** 2 - float(log_std)
            - 0.5 * np.log(2 * np.pi)).sum(1)
    adv = act[:, 0] - act[:, 0].mean()                                  # rewarded: a larger markup offset
    batch = dict(gaps=gaps, scalars=scalars, actions=act, logp_old=logp, adv=adv, ret=np.zeros(512))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    hsn.ppo_update(net, opt, batch, rng)
    with torch.no_grad():
        new_mean, _ = net.policy(net.features(gaps, scalars))
    assert float(new_mean[:, 0].mean()) > float(mean[:, 0].mean()) + 1e-3
