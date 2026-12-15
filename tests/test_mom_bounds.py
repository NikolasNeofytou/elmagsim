"""Checks for stored energies and the shape Q bound (src/emwavesim/mom/bounds.py).
Run with: PYTHONPATH=src python3 -m pytest -q tests/test_mom_bounds.py"""
import numpy as np
import pytest

from emwavesim.mom import bounds as B
from emwavesim.mom import thinwire as T

F = T.C0  # wavelength 1 m


def test_energy_difference_is_the_reactance():
    Xe, Xm, R, _ = B.energy_matrices(0.2, 1e-3, F, 21)
    Z, _ = T.impedance_matrix(0.2, 1e-3, F, 21)
    assert np.allclose(Xm - Xe, Z.imag, atol=1e-9 * np.abs(Z.imag).max())
    assert np.allclose(R, Z.real)


@pytest.mark.parametrize("L,a", [(0.1, 1e-3), (0.2, 1e-3), (0.3, 5e-3)])
def test_energy_q_matches_impedance_q(L, a):
    """Two independent scorers: Q from the stored energies of the solved current, and
    Yaghjian-Best Q from the impedance's frequency derivative (same delta-gap feed)."""
    Xe, Xm, R, _ = B.energy_matrices(L, a, F, 41)
    s = T.solve_dipole(L, a, F, 41, feed="gap")
    q_energy = B.q_of_current(s.currents, Xe, Xm, R)[0]
    q_z, _ = T.q_from_impedance(L, a, F, 41, feed="gap")
    assert q_energy == pytest.approx(q_z, rel=0.03)


@pytest.mark.parametrize("L,a", [(0.05, 1e-3), (0.2, 1e-3), (0.4, 5e-3)])
def test_bound_is_between_chu_and_the_fed_dipole(L, a):
    qb = B.q_lower_bound(L, a, F, 41, n_nu=41)[0]
    q_fed, _ = T.q_from_impedance(L, a, F, 41)
    assert T.chu_q(np.pi * L) < qb <= q_fed * 1.001


def test_bound_converges():
    q21 = B.q_lower_bound(0.1, 1e-3, F, 21, n_nu=41)[0]
    q81 = B.q_lower_bound(0.1, 1e-3, F, 81, n_nu=41)[0]
    assert q81 == pytest.approx(q21, rel=0.03)


# ---- broken twin ----

def test_twin_without_the_sine_correction_is_caught():
    """Drop Vandenbosch's sin(kR) terms (the naive 'cos/R only' energies): at a larger size the
    energy Q no longer matches the impedance Q."""
    L, a, n = 0.4, 5e-3, 41
    w = 2 * np.pi * F
    Z, nodes, A, S = T.impedance_matrix(L, a, F, n, parts=True)
    Xm_naive = w * T.MU0 * A.real
    Xe_naive = S.real / (w * T.EPS0)
    s = T.solve_dipole(L, a, F, n, feed="gap")
    q_naive = B.q_of_current(s.currents, Xe_naive, Xm_naive, Z.real)[0]
    q_z, _ = T.q_from_impedance(L, a, F, n, feed="gap")
    assert abs(q_naive - q_z) / q_z > 0.1
