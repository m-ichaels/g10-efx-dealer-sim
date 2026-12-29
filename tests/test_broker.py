"""F9: the broker's equilibrium coefficients of arXiv:2401.05257 (g10desk/broker.py) against the test vector computed
from the paper's printed ODEs with its Section 4 parameters."""
import numpy as np

from g10desk import broker

VECTOR = {   # t: (g^a, h^a, g^b, h^b, g^c, h^c)
    0.0: (63.1960, 63.8382, -3.3739, -1.8377, -0.24337, -2.9650),
    0.5: (57.1268, 53.8616, -3.6630, -2.4005, -0.24551, -3.2611),
    0.9: (21.4593, 18.2632, -10.4822, -10.0034, -0.24922, -10.1667),
    0.95: (11.7465, 10.0513, -20.0221, -19.3666, -0.24890, -19.6790),
    0.99: (2.6811, 2.4633, -91.1673, -81.3941, -0.24354, -89.3303),
}


def test_the_coefficients_reproduce_the_papers_parameter_set():
    t, x = broker.coefficients(1.0, 5.0, 1e-3, 1e-3, 1.2e-3, 1.0, 1e-2, 1.0, 1e-2)
    for tt, want in VECTOR.items():
        got = x[int(round(tt * (t.size - 1)))]
        assert np.allclose(got, want, rtol=2e-4, atol=1e-4), (tt, got, want)
    qa, cq, cb = broker.rule(x[0])
    assert np.allclose([qa, cq, cb], [1.0102, 1.5705, -2.7192], atol=1e-4)
    assert abs(broker.rule(x[-2])[0] - 1e-3 / 1.2e-3) < 5e-3                 # q^a tends to eta^I / eta^B at T
