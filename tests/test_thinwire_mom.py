"""Checks for the thin-wire method of moments (src/emwavesim/mom/thinwire.py).

Run with: PYTHONPATH=src python3 -m pytest -q tests/test_thinwire_mom.py
Wavelength 1 m throughout (frequency = c)."""
import numpy as np
import pytest

from emwavesim.mom import thinwire as T

F = T.C0  # lambda = 1 m


def test_power_balance_delta_gap():
    """Input power equals the power radiated by the solved current (no loss, exact for a gap)."""
    for L in (0.1, 0.5, 0.9):
        s = T.solve_dipole(L, 1e-3, F, 41, feed="gap")
        assert T.input_power(s) == pytest.approx(T.radiated_power(s), rel=1e-4)


def test_galerkin_matrix_is_symmetric():
    Z, _ = T.impedance_matrix(0.5, 1e-3, F, 21)
    assert np.allclose(Z, Z.T, rtol=1e-10, atol=1e-8)


def test_half_wave_resonance():
    """Textbook: a thin dipole (a = 0.001 lambda) resonates near 0.475 lambda with R ~ 70 ohms."""
    Ls = np.linspace(0.46, 0.49, 7)
    X = np.array([T.solve_dipole(L, 1e-3, F, 41).impedance.imag for L in Ls])
    i = np.where(np.diff(np.sign(X)))[0][0]
    Lr = Ls[i] - X[i] * (Ls[i + 1] - Ls[i]) / (X[i + 1] - X[i])
    assert 0.47 < Lr < 0.48
    assert 65 < T.solve_dipole(Lr, 1e-3, F, 41).impedance.real < 76


def test_frill_feed_converges():
    z41 = T.solve_dipole(0.1, 1e-3, F, 41).impedance
    z81 = T.solve_dipole(0.1, 1e-3, F, 81).impedance
    assert abs(z81 - z41) / abs(z41) < 0.01


def test_q_converges_and_respects_chu():
    q21, _ = T.q_from_impedance(0.1, 1e-3, F, 21)
    q61, _ = T.q_from_impedance(0.1, 1e-3, F, 61)
    assert q61 == pytest.approx(q21, rel=0.02)
    for L, a in ((0.1, 1e-3), (0.2, 5e-3), (0.4, 5e-3)):
        q, _ = T.q_from_impedance(L, a, F, 39)
        assert q > T.chu_q(np.pi * L)          # no antenna beats the Chu floor


def test_thicker_wire_has_lower_q():
    q_thin, _ = T.q_from_impedance(0.3, 1e-4, F, 41)
    q_thick, _ = T.q_from_impedance(0.3, 5e-3, F, 41)
    assert q_thick < q_thin


# ---- broken twins ----

def test_twin_segments_shorter_than_radius_are_refused():
    with pytest.raises(ValueError):
        T.solve_dipole(0.05, 1e-2, F, 41)


def test_twin_wrong_sign_of_scalar_potential_is_caught():
    """Flip the charge (scalar-potential) term: the short dipole turns inductive and the
    textbook resonance disappears, so the real model and the twin are told apart."""
    n = 21
    Z, nodes, A, S = T.impedance_matrix(0.1, 1e-3, F, n, parts=True)
    w = 2 * np.pi * F
    Zbad = 1j * w * T.MU0 * A - S / (1j * w * T.EPS0)
    V = np.zeros(n, complex)
    V[n // 2] = 1.0
    z_good = 1 / np.linalg.solve(Z, V)[n // 2]
    z_bad = 1 / np.linalg.solve(Zbad, V)[n // 2]
    assert z_good.imag < 0 < z_bad.imag
