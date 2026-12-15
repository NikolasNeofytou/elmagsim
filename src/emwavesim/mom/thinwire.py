"""Thin-wire method of moments for a straight, centre-fed wire antenna.

Frequency domain, time convention e^{+jwt}. A wire of length L and radius a lies on the z axis
from -L/2 to L/2. The axial current I(z) is expanded in N triangle (piecewise-linear) basis
functions that vanish at both ends, and the electric-field integral equation in mixed-potential
form is tested with the same functions (Galerkin):

    Z_mn = jw mu  int int f_m(z) f_n(z') G(z, z') dz' dz
         + 1/(jw eps) int int f_m'(z) f_n'(z') G(z, z') dz' dz,

with the reduced thin-wire kernel G = exp(-jkR) / (4 pi R), R = sqrt((z - z')^2 + a^2).
A delta-gap source of 1 V at z = 0 gives V_m = f_m(0). The 1/R part of the kernel is integrated
in closed form over each source segment, so the near-singular self terms are accurate even when
a is much smaller than a segment.

The module also computes, independently of the impedance matrix, the radiated power by
integrating the far field of the solved current over the sphere. Input power and radiated power
must agree (there is no loss), which is the main self-check.
"""
from dataclasses import dataclass

import numpy as np

C0 = 299_792_458.0
MU0 = 4e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0 ** 2)
ETA0 = MU0 * C0


@dataclass
class WireSolution:
    frequency: float
    length: float
    radius: float
    nodes: np.ndarray          # node positions z_0..z_{N+1}
    currents: np.ndarray       # current at the interior nodes (amplitudes of the triangles)
    impedance: complex         # input impedance, ohms

    @property
    def k(self):
        return 2 * np.pi * self.frequency / C0


def _segment_static_integrals(z, z1, z2, a):
    """For observation points z (array) and a source segment [z1, z2]:
    S0 = int dz' / R  and  S1 = int (z' - z) / R dz', with R = sqrt((z - z')^2 + a^2)."""
    u1, u2 = z1 - z, z2 - z
    S0 = np.arcsinh(u2 / a) - np.arcsinh(u1 / a)
    S1 = np.sqrt(u2 ** 2 + a ** 2) - np.sqrt(u1 ** 2 + a ** 2)
    return S0, S1


def impedance_matrix(length, radius, frequency, n_basis, quad=8, parts=False):
    """Galerkin impedance matrix for n_basis triangles on n_basis + 1 equal segments.
    With parts=True, also return the vector-potential (A) and scalar-potential (S) integrals."""
    k = 2 * np.pi * frequency / C0
    w = 2 * np.pi * frequency
    nseg = n_basis + 1
    nodes = np.linspace(-length / 2, length / 2, nseg + 1)
    d = nodes[1] - nodes[0]
    gx, gw = np.polynomial.legendre.leggauss(quad)
    # Quadrature points on every segment (observation and smooth-part source points).
    zq = (nodes[:-1, None] + 0.5 * d * (gx[None, :] + 1)).ravel()      # (nseg*quad,)
    wq = np.tile(0.5 * d * gw, nseg)
    seg_of = np.repeat(np.arange(nseg), quad)

    # Segment-to-segment kernels, for the linear pieces of the basis:
    # on segment s, a triangle is either rising (t = (z - z_s)/d) or falling (1 - t).
    # We need, for observation point z and source segment s:
    #   P0[z, s] = int_s G dz',   P1[z, s] = int_s G (z' - z_s)/d dz'.
    Z = zq[:, None]
    zs = zq[None, :]
    R = np.sqrt((Z - zs) ** 2 + radius ** 2)
    smooth = (np.exp(-1j * k * R) - 1.0) / R                              # bounded
    P0 = np.zeros((len(zq), nseg), complex)
    P1 = np.zeros((len(zq), nseg), complex)
    for s in range(nseg):
        cols = seg_of == s
        tq = (zq[cols] - nodes[s]) / d
        P0[:, s] = smooth[:, cols] @ wq[cols]
        P1[:, s] = (smooth[:, cols] * tq[None, :]) @ wq[cols]
        S0, S1 = _segment_static_integrals(zq, nodes[s], nodes[s + 1], radius)
        # int (z' - z_s)/d / R = (S1 + (z - z_s) S0) / d
        P0[:, s] += S0
        P1[:, s] += (S1 + (zq - nodes[s]) * S0) / d
    P0 /= 4 * np.pi
    P1 /= 4 * np.pi

    # Basis n (1..n_basis) rises on segment n-1 and falls on segment n.
    tq_obs = (zq - nodes[seg_of]) / d
    A = np.zeros((n_basis, n_basis), complex)   # vector-potential part
    S = np.zeros((n_basis, n_basis), complex)   # scalar-potential part
    for n in range(1, n_basis + 1):
        # source triangle n: f_n = t on seg n-1, (1 - t) on seg n; derivative +1/d, -1/d
        g_f = P1[:, n - 1] + (P0[:, n] - P1[:, n])          # int f_n G
        g_d = (P0[:, n - 1] - P0[:, n]) / d                 # int f_n' G
        for m in range(1, n_basis + 1):
            om = (seg_of == m - 1)
            of = (seg_of == m)
            fm = np.where(om, tq_obs, 0.0) + np.where(of, 1 - tq_obs, 0.0)
            dm = np.where(om, 1.0 / d, 0.0) + np.where(of, -1.0 / d, 0.0)
            A[m - 1, n - 1] = np.sum(wq * fm * g_f)
            S[m - 1, n - 1] = np.sum(wq * dm * g_d)
    Zmat = 1j * w * MU0 * A + S / (1j * w * EPS0)
    if parts:
        return Zmat, nodes, A, S
    return Zmat, nodes


def frill_field(z, radius, outer, k):
    """Axial incident field of a 1 V magnetic frill (a coaxial aperture, radii a and b) on the
    wire axis: E_z = [exp(-jkR1)/R1 - exp(-jkR2)/R2] / (2 ln(b/a)), R1,2 = sqrt(z^2 + a^2, b^2).
    Unlike a delta gap, it gives an input impedance that converges as segments shrink."""
    R1 = np.sqrt(z ** 2 + radius ** 2)
    R2 = np.sqrt(z ** 2 + outer ** 2)
    return (np.exp(-1j * k * R1) / R1 - np.exp(-1j * k * R2) / R2) / (2 * np.log(outer / radius))


def solve_dipole(length, radius, frequency, n_basis=41, quad=8, feed="frill", outer_ratio=2.3):
    """Centre-fed dipole (n_basis odd so a basis peak sits at the feed).
    feed = "frill" (default, coaxial frill with b = outer_ratio * a) or "gap" (delta gap)."""
    assert n_basis % 2 == 1, "use an odd number of basis functions"
    d = length / (n_basis + 1)
    if d < radius:
        raise ValueError(f"segments ({d:.3g}) shorter than the radius ({radius:.3g}): "
                         "the thin-wire kernel is not valid; use fewer basis functions")
    Zmat, nodes = impedance_matrix(length, radius, frequency, n_basis, quad)
    if feed == "gap":
        V = np.zeros(n_basis, complex)
        V[n_basis // 2] = 1.0
    else:
        k = 2 * np.pi * frequency / C0
        gx, gw = np.polynomial.legendre.leggauss(16)
        V = np.zeros(n_basis, complex)
        for m in range(1, n_basis + 1):
            for seg, rising in ((m - 1, True), (m, False)):
                z = nodes[seg] + 0.5 * d * (gx + 1)
                t = (z - nodes[seg]) / d
                f = t if rising else 1 - t
                V[m - 1] += np.sum(0.5 * d * gw * f * frill_field(z, radius, outer_ratio * radius, k))
    I = np.linalg.solve(Zmat, V)
    Zin = 1.0 / I[n_basis // 2]
    return WireSolution(frequency, length, radius, nodes, I, Zin)


def radiated_power(sol, n_theta=721):
    """Radiated power from the far field of the piecewise-linear current, integrated over the
    sphere. Independent of the impedance matrix."""
    k = sol.k
    th = np.linspace(1e-6, np.pi - 1e-6, n_theta)
    nodes = sol.nodes
    I = np.concatenate(([0], sol.currents, [0]))
    # array factor F(theta) = int I(z) exp(jkz cos theta) dz for a piecewise-linear I: exact.
    F = np.zeros_like(th, dtype=complex)
    u = k * np.cos(th)
    for s in range(len(nodes) - 1):
        z1, z2, i1, i2 = nodes[s], nodes[s + 1], I[s], I[s + 1]
        d = z2 - z1
        # int_{z1}^{z2} (i1 + (i2 - i1)(z - z1)/d) e^{j u z} dz, closed form with a series near u = 0
        small = np.abs(u * d) < 1e-6
        us = np.where(small, 1.0, u)
        e1, e2 = np.exp(1j * us * z1), np.exp(1j * us * z2)
        lin0 = (e2 - e1) / (1j * us)
        lin1 = (z2 * e2 - z1 * e1) / (1j * us) + (e2 - e1) / us ** 2
        val = i1 * lin0 + (i2 - i1) / d * (lin1 - z1 * lin0)
        approx = (i1 + i2) / 2 * d * np.exp(1j * u * (z1 + z2) / 2)
        F += np.where(small, approx, val)
    # E_theta = j eta k sin(theta) F e^{-jkr} / (4 pi r); P = int |E|^2 / (2 eta) r^2 dOmega
    integrand = (ETA0 * k ** 2 / (32 * np.pi ** 2)) * np.abs(F) ** 2 * np.sin(th) ** 3
    return float(np.trapezoid(integrand, th) * 2 * np.pi)


def input_power(sol):
    """Power delivered by the 1 V source, taken as 0.5 Re(V I*) at the feed node.
    Exact for the delta gap; for the frill it is the usual feed-point convention."""
    return 0.5 * float(np.real(1.0 / np.conj(sol.impedance)))


def q_from_impedance(length, radius, frequency, n_basis=41, rel_step=1e-3, feed="frill"):
    """Yaghjian-Best estimate of the tuned radiation Q,
    Q_Z = w / (2R) * sqrt(R'^2 + (X' + |X|/w)^2), derivatives by central differences."""
    w = 2 * np.pi * frequency
    dw = rel_step * w
    zp = solve_dipole(length, radius, frequency * (1 + rel_step), n_basis, feed=feed).impedance
    zm = solve_dipole(length, radius, frequency * (1 - rel_step), n_basis, feed=feed).impedance
    z0 = solve_dipole(length, radius, frequency, n_basis, feed=feed).impedance
    dz = (zp - zm) / (2 * dw)
    R, X = z0.real, z0.imag
    return w / (2 * R) * np.sqrt(dz.real ** 2 + (dz.imag + abs(X) / w) ** 2), z0


def chu_q(ka):
    """Chu-McLean lower bound for one TM_1 mode."""
    return 1 / ka ** 3 + 1 / ka
