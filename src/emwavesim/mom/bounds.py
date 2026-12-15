"""Stored energies and the current-optimisation Q bound for thin straight wires.

For a current I(z) on the wire (triangle-basis amplitudes, as in thinwire.py), the stored
magnetic and electric energies follow Vandenbosch (IEEE TAP 2010) / Geyi:

  W_m = mu/(16 pi) iint [ J.J* cos(kR)/R - (k/2)(J.J* - div J div J*/k^2) sin(kR) ]
  W_e = mu/(16 pi k^2) iint [ div J div J* cos(kR)/R - (k/2)(k^2 J.J* - div J div J*) sin(kR) ]

Written as "reactance" matrices so that 2w W = (1/2) I^H X I and P_rad = (1/2) I^H R I:

  X_m = w mu Re(A) - (w mu k / 8 pi) (B1 - B2/k^2)
  X_e = Re(S)/(w eps) - (w mu k / 8 pi) (B1 - B2/k^2)
  R   = Re(Z),   X_m - X_e = Im(Z)

with A, S the vector- and scalar-potential integrals of thinwire.impedance_matrix and
B1 = iint f_m f_n sin(kR), B2 = iint f_m' f_n' sin(kR) (smooth, by quadrature).

The Q of a current I is max(I^H X_e I, I^H X_m I) / I^H R I. The lowest Q over *all* currents on
the shape is bounded below by the dual problem
  Q_lb = max_{nu in [0,1]} min_I I^H (nu X_e + (1-nu) X_m) I / I^H R I,
(Gustafsson, Capek and coworkers), computed here from the largest generalised eigenvalue of
(R, nu X_e + (1 - nu) X_m).
"""
import numpy as np

from . import thinwire as T


def _basis_on_quadrature(nodes, n_basis, quad):
    nseg = len(nodes) - 1
    d = nodes[1] - nodes[0]
    gx, gw = np.polynomial.legendre.leggauss(quad)
    zq = (nodes[:-1, None] + 0.5 * d * (gx[None, :] + 1)).ravel()
    wq = np.tile(0.5 * d * gw, nseg)
    seg = np.repeat(np.arange(nseg), quad)
    t = (zq - nodes[seg]) / d
    F = np.zeros((n_basis, len(zq)))
    D = np.zeros((n_basis, len(zq)))
    for m in range(1, n_basis + 1):
        up, down = seg == m - 1, seg == m
        F[m - 1] = np.where(up, t, 0) + np.where(down, 1 - t, 0)
        D[m - 1] = np.where(up, 1 / d, 0) + np.where(down, -1 / d, 0)
    return zq, wq, F, D


def energy_matrices(length, radius, frequency, n_basis=41, quad=8):
    """Return (X_e, X_m, R, nodes) for the wire, all real symmetric n_basis x n_basis."""
    w = 2 * np.pi * frequency
    k = w / T.C0
    Z, nodes, A, S = T.impedance_matrix(length, radius, frequency, n_basis, quad, parts=True)
    zq, wq, F, D = _basis_on_quadrature(nodes, n_basis, quad)
    Rq = np.sqrt((zq[:, None] - zq[None, :]) ** 2 + radius ** 2)
    sk = np.sin(k * Rq)
    Fw, Dw = F * wq, D * wq
    B1 = Fw @ sk @ Fw.T
    B2 = Dw @ sk @ Dw.T
    corr = (w * T.MU0 * k / (8 * np.pi)) * (B1 - B2 / k ** 2)
    Xm = w * T.MU0 * A.real - corr
    Xe = S.real / (w * T.EPS0) - corr
    R = Z.real
    sym = lambda M: 0.5 * (M + M.T)
    return sym(Xe), sym(Xm), sym(R), nodes


def q_of_current(I, Xe, Xm, R):
    I = np.asarray(I)
    we = np.real(np.conj(I) @ Xe @ I)
    wm = np.real(np.conj(I) @ Xm @ I)
    p = np.real(np.conj(I) @ R @ I)
    return max(we, wm) / p, we / p, wm / p


def _min_ratio(X, R):
    """min_I I^T X I / I^T R I for X positive definite: 1 / largest eigenvalue of X^-1/2 R X^-1/2."""
    L = np.linalg.cholesky(X)
    Li = np.linalg.inv(L)
    M = Li @ R @ Li.T
    lam, vec = np.linalg.eigh(0.5 * (M + M.T))
    return 1.0 / lam[-1], Li.T @ vec[:, -1]


def q_lower_bound(length, radius, frequency, n_basis=41, n_nu=201):
    """Dual bound on the lowest Q of any current on the wire's shape, and its optimal current."""
    Xe, Xm, R, nodes = energy_matrices(length, radius, frequency, n_basis)
    best = (-np.inf, None, None)
    for nu in np.linspace(0.0, 1.0, n_nu):
        X = nu * Xe + (1 - nu) * Xm
        try:
            q, I = _min_ratio(X, R)
        except np.linalg.LinAlgError:     # X not positive definite at this nu: skip
            continue
        if q > best[0]:
            best = (q, nu, I)
    return best[0], best[1], best[2], (Xe, Xm, R)
