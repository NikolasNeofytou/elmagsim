"""How far a thin straight dipole sits above the Chu limit, and how much of that is its shape.

Thin-wire method of moments (src/emwavesim/mom/), frill feed, Q from the impedance
(Yaghjian-Best); shape bound = lowest Q any axial current on the same wire can have
(current optimisation, dual bound); Chu = bound for any antenna in the enclosing sphere.
Run: PYTHONPATH=src python3 demo_mom_q.py
"""
import numpy as np

from emwavesim.mom import bounds as B
from emwavesim.mom import thinwire as T

F = T.C0  # wavelength 1 m
print(f"{'a/lambda':>9} {'L/lambda':>8} {'ka':>6} {'Q fed':>9} {'Q shape':>9} {'Q Chu':>8}"
      f" {'fed/shape':>10} {'shape/Chu':>10}")
for a in (1e-4, 1e-3, 5e-3):
    for L in (0.05, 0.1, 0.2, 0.3, 0.4):
        n = min(41, int(L / a) // 2 * 2 - 1)
        if n < 11:
            continue
        q_fed, _ = T.q_from_impedance(L, a, F, n)
        q_shape = B.q_lower_bound(L, a, F, n, n_nu=41)[0]
        q_chu = T.chu_q(np.pi * L)
        print(f"{a:9.0e} {L:8.2f} {np.pi * L:6.3f} {q_fed:9.1f} {q_shape:9.1f} {q_chu:8.1f}"
              f" {q_fed / q_shape:10.2f} {q_shape / q_chu:10.2f}")
