"""Checks for the RWG plate solver (src/emwavesim/mom/rwg.py).
Run with: PYTHONPATH=src python3 -m pytest -q tests/test_mom_rwg.py   (about 20 s)"""
import numpy as np
import pytest

from emwavesim.mom import bounds as B
from emwavesim.mom import rwg
from emwavesim.mom import thinwire as T

F = T.C0  # wavelength 1 m


def test_static_integrals_match_brute_force():
    m = rwg.build_mesh(np.array([[0, 0], [1, 0], [0.3, 0.8]]), [[0, 1, 2]])
    r = np.array([[2.0, 1.5], [-0.5, 0.2], [0.4, 0.3]])
    S0, S1 = rwg.static_integrals(m, r)
    n = 800
    u = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(u, u)
    keep = U + V < 1
    P = m.points
    pts = P[0] + np.outer(U[keep], P[1] - P[0]) + np.outer(V[keep], P[2] - P[0])
    dA = m.area[0] / keep.sum()
    for i, ri in enumerate(r):
        d = pts - ri
        R = np.linalg.norm(d, axis=1)
        tol = 1e-3 if i < 2 else 3e-3      # midpoint rule error; the last point is inside
        assert S0[i, 0] == pytest.approx((1 / R).sum() * dA, rel=tol)
        assert np.allclose(S1[i, 0], (d / R[:, None]).sum(0) * dA, rtol=10 * tol, atol=1e-3)


@pytest.fixture(scope="module")
def strip():
    m = rwg.rectangle_mesh(0.2, 0.004, 40, 2)
    Z, Xe, Xm, R = rwg.matrices(m, F)
    I, zin = rwg.solve_gap(m, F, Z=Z)
    return m, Z, Xe, Xm, R, I, zin


def test_power_balance(strip):
    m, Z, Xe, Xm, R, I, zin = strip
    pin = 0.5 * np.real(1 / np.conj(zin))
    assert pin == pytest.approx(rwg.radiated_power(m, I, F), rel=1e-3)


def test_strip_matches_equivalent_wire(strip):
    """A strip of width w behaves like a wire of radius w/4."""
    zin = strip[-1]
    zw = T.solve_dipole(0.2, 0.001, F, 41, feed="gap").impedance
    assert abs(zin - zw) / abs(zw) < 0.05
    assert zin.real == pytest.approx(zw.real, rel=0.05)


def test_energy_q_matches_impedance_q(strip):
    m, Z, Xe, Xm, R, I, z0 = strip
    q_energy = rwg.q_of_current(I, Xe, Xm, R)
    h = 1e-3
    zp = rwg.solve_gap(m, F * (1 + h))[1]
    zm = rwg.solve_gap(m, F * (1 - h))[1]
    w = 2 * np.pi * F
    dz = (zp - zm) / (2 * h * w)
    q_z = w / (2 * z0.real) * np.sqrt(dz.real ** 2 + (dz.imag + abs(z0.imag) / w) ** 2)
    assert q_energy == pytest.approx(q_z, rel=0.02)


def test_strip_bound_matches_wire_bound(strip):
    m, Z, Xe, Xm, R, I, z0 = strip
    qb = rwg.q_lower_bound(Xe, Xm, R, 41)[0]
    qw = B.q_lower_bound(0.2, 0.001, F, 41, n_nu=41)[0]
    assert qb == pytest.approx(qw, rel=0.03)


def test_disk_bound_approaches_polarisability_theory():
    """Small-ka limit for a PEC disk: Q_lb (ka)^3 -> 6 pi / (gamma_e + gamma_m) / a^3 with
    in-plane electric 16a^3/3 and normal magnetic 8a^3/3 polarisabilities: 3 pi / 4 = 2.356.
    The ring mesh converges from above (6 rings: 2.46; 10 rings: 2.41)."""
    ka = 0.1
    a = ka / (2 * np.pi)
    m = rwg.disk_mesh(a, 6)
    qb = rwg.q_lower_bound(*rwg.matrices(m, F)[1:], 51)[0]
    assert 3 * np.pi / 4 < qb * ka ** 3 < 1.06 * 3 * np.pi / 4


def test_shapes_order_and_chu():
    ka = 0.5
    a = ka / (2 * np.pi)
    chu = T.chu_q(ka)
    s = 2 * a / np.sqrt(2) * 0.999
    q_strip = rwg.q_lower_bound(*rwg.matrices(rwg.rectangle_mesh(2 * a * 0.999, 2 * a / 50, 50, 1), F)[1:], 21)[0]
    q_plate = rwg.q_lower_bound(*rwg.matrices(rwg.rectangle_mesh(s, s, 8, 8), F)[1:], 21)[0]
    q_disk = rwg.q_lower_bound(*rwg.matrices(rwg.disk_mesh(a * 0.999, 5), F)[1:], 21)[0]
    assert chu < q_disk < q_plate < q_strip


def test_rectangle_two_to_one_matches_capek_table():
    """Capek et al., 'Optimal planar electric dipole antennas' (arXiv 1808.10755), Table I:
    (ka)^3 Q_lb = 4.3 for a rectangle with L/W = 2. Converges from above with the mesh
    (4.44, 4.38, 4.34, 4.32 for 12x6 ... 24x12)."""
    ka = 0.1
    a = ka / (2 * np.pi)
    L = 2 * a / np.sqrt(1.25)
    qb = rwg.q_lower_bound(*rwg.matrices(rwg.rectangle_mesh(L, L / 2, 16, 8), F)[1:], 51)[0]
    assert 4.3 < qb * ka ** 3 < 1.03 * 4.3


# ---- broken twin ----

def test_twin_without_the_static_term_is_caught(monkeypatch):
    """Drop the closed-form integral of 1/R over each source triangle (keep only the smooth
    remainder): the strip no longer matches the wire."""
    real = rwg.static_integrals

    def broken(mesh, r):
        S0, S1 = real(mesh, r)
        return 0 * S0, S1
    monkeypatch.setattr(rwg, "static_integrals", broken)
    m = rwg.rectangle_mesh(0.2, 0.004, 40, 2)
    _, zin = rwg.solve_gap(m, F)
    zw = T.solve_dipole(0.2, 0.001, F, 41, feed="gap").impedance
    assert abs(zin - zw) / abs(zw) > 0.05
