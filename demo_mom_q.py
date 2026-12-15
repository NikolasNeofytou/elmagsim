"""How far a thin straight dipole sits above the Chu limit.

Thin-wire method of moments (src/emwavesim/mom/thinwire.py), frill feed, Q from the impedance
(Yaghjian-Best), ka = pi L / lambda for the smallest enclosing sphere.
Run: PYTHONPATH=src python3 demo_mom_q.py
"""
import numpy as np

from emwavesim.mom import thinwire as T

F = T.C0  # wavelength 1 m
print(f"{'a/lambda':>9} {'L/lambda':>9} {'ka':>6} {'Q (MoM)':>10} {'Q Chu':>8} {'ratio':>7}")
for a in (1e-4, 1e-3, 5e-3):
    for L in (0.05, 0.1, 0.2, 0.3, 0.4):
        n = min(41, int(L / a) // 2 * 2 - 1)
        if n < 11:
            continue
        q, _ = T.q_from_impedance(L, a, F, n)
        ka = np.pi * L
        print(f"{a:9.0e} {L:9.2f} {ka:6.3f} {q:10.1f} {T.chu_q(ka):8.1f} {q / T.chu_q(ka):7.2f}")
