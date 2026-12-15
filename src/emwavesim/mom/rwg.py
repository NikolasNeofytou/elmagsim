"""Method of moments with RWG basis functions on planar triangle meshes (PEC plates).

Frequency domain, e^{+jwt}. All triangles lie in the plane z = 0. The surface current is
expanded in Rao-Wilton-Glisson (RWG) functions, one per interior edge, and the EFIE in
mixed-potential form is tested with the same functions (Galerkin):

    Z_mn = jw mu  iint f_m . f_n G  +  1/(jw eps) iint (div f_m)(div f_n) G,
    G = exp(-jkR) / (4 pi R).

The 1/R part of G is integrated over each source triangle in closed form (Wilton et al., IEEE TAP
1984, in-plane case); the bounded remainder (exp(-jkR) - 1)/R by quadrature. The stored-energy
matrices X_e, X_m and the current-optimisation Q bound follow bounds.py (Vandenbosch's energies).

Meshes: `grid_mesh` triangulates any union of grid cells (strips, plates, meanders); `disk_mesh`
uses Delaunay on rings of points.
"""
from dataclasses import dataclass

import numpy as np

from .thinwire import C0, EPS0, ETA0, MU0

# Symmetric 7-point rule on a triangle (Dunavant degree 5): barycentric coords and weights.
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
_BARY = np.array([[1 / 3, 1 / 3, 1 / 3],
                  [_A1, _B1, _B1], [_B1, _A1, _B1], [_B1, _B1, _A1],
                  [_A2, _B2, _B2], [_B2, _A2, _B2], [_B2, _B2, _A2]])
_W = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)


@dataclass
class Mesh:
    points: np.ndarray      # (Np, 2)
    tris: np.ndarray        # (Nt, 3), counter-clockwise
    # RWG data, one row per interior edge
    edge_nodes: np.ndarray  # (Nb, 2)
    tplus: np.ndarray       # (Nb,)
    tminus: np.ndarray      # (Nb,)
    vplus: np.ndarray       # (Nb, 2) free vertex of T+
    vminus: np.ndarray      # (Nb, 2) free vertex of T-
    length: np.ndarray      # (Nb,)
    area: np.ndarray        # (Nt,)

    @property
    def n_basis(self):
        return len(self.length)

    def radius(self):
        """Radius of the smallest circle centred at the centroid of the points' bounding box."""
        c = 0.5 * (self.points.min(0) + self.points.max(0))
        return float(np.max(np.linalg.norm(self.points - c, axis=1)))


def build_mesh(points, tris):
    points = np.asarray(points, float)
    tris = np.asarray(tris, int).copy()
    # orient counter-clockwise
    p = points[tris]
    cross = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - \
            (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    flip = cross < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    area = 0.5 * np.abs(cross)
    edges = {}
    for t, (a, b, c) in enumerate(tris):
        for (i, j, free) in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(i, j), max(i, j))
            edges.setdefault(key, []).append((t, free))
    en, tp, tm, vp, vm, ln = [], [], [], [], [], []
    for (i, j), owners in edges.items():
        if len(owners) != 2:
            continue
        (t1, f1), (t2, f2) = owners
        en.append((i, j))
        tp.append(t1)
        tm.append(t2)
        vp.append(points[f1])
        vm.append(points[f2])
        ln.append(np.linalg.norm(points[i] - points[j]))
    return Mesh(points, tris, np.array(en), np.array(tp), np.array(tm), np.array(vp),
                np.array(vm), np.array(ln), area)


def grid_mesh(mask, cell):
    """Triangulate the True cells of a 2-D boolean mask (rows = y, cols = x), cell size `cell`,
    two triangles per square; shared nodes are merged so the mesh is conforming."""
    mask = np.asarray(mask, bool)
    ny, nx = mask.shape
    node = {}
    pts, tris = [], []

    def nid(ix, iy):
        if (ix, iy) not in node:
            node[(ix, iy)] = len(pts)
            pts.append((ix * cell, iy * cell))
        return node[(ix, iy)]

    for iy in range(ny):
        for ix in range(nx):
            if not mask[iy, ix]:
                continue
            a, b, c, d = nid(ix, iy), nid(ix + 1, iy), nid(ix + 1, iy + 1), nid(ix, iy + 1)
            if (ix + iy) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    pts = np.array(pts, float)
    pts -= 0.5 * (pts.min(0) + pts.max(0))
    return build_mesh(pts, tris)


def rectangle_mesh(width, height, nx, ny):
    m = grid_mesh(np.ones((ny, nx), bool), 1.0)
    pts = m.points * np.array([width / nx, height / ny])
    return build_mesh(pts, m.tris)


def disk_mesh(radius, rings=6):
    from scipy.spatial import Delaunay
    pts = [(0.0, 0.0)]
    for i in range(1, rings + 1):
        n = 6 * i
        th = 2 * np.pi * (np.arange(n) + 0.5 * (i % 2)) / n
        r = radius * i / rings
        pts += list(zip(r * np.cos(th), r * np.sin(th)))
    pts = np.array(pts)
    return build_mesh(pts, Delaunay(pts).simplices)


# ---------- integrals ----------

def _quad_points(mesh):
    P = mesh.points[mesh.tris]                       # (Nt, 3, 2)
    q = np.einsum("qi,tid->tqd", _BARY, P)           # (Nt, 7, 2)
    w = mesh.area[:, None] * _W[None, :]             # (Nt, 7)
    return q.reshape(-1, 2), w.ravel()


def static_integrals(mesh, r):
    """For observation points r (M, 2) in the plane and every triangle T:
    S0[m, t] = int_T 1/|r - r'| dS',  S1[m, t, :] = int_T (r' - r)/|r - r'| dS'.
    Closed form for the in-plane case (Wilton et al. 1984)."""
    P = mesh.points[mesh.tris]                       # (Nt, 3, 2)
    M = len(r)
    S0 = np.zeros((M, len(P)))
    S1 = np.zeros((M, len(P), 2))
    for i in range(3):
        a = P[:, i]                                  # edge start (Nt, 2)
        b = P[:, (i + 1) % 3]
        L = np.linalg.norm(b - a, axis=1)
        lhat = (b - a) / L[:, None]
        uhat = np.stack((lhat[:, 1], -lhat[:, 0]), axis=1)     # outward for CCW triangles
        da = a[None] - r[:, None]                    # (M, Nt, 2)
        db = b[None] - r[:, None]
        lm = np.einsum("mtd,td->mt", da, lhat)
        lp = np.einsum("mtd,td->mt", db, lhat)
        P0 = np.einsum("mtd,td->mt", da, uhat)
        Rm = np.linalg.norm(da, axis=2)
        Rp = np.linalg.norm(db, axis=2)
        num, den = Rp + lp, Rm + lm
        ok = (np.abs(P0) > 1e-12 * L[None]) & (num > 0) & (den > 0)
        lg = np.where(ok, np.log(np.where(ok, num, 1) / np.where(ok, den, 1)), 0.0)
        S0 += P0 * lg
        S1 += 0.5 * uhat[None] * (P0 ** 2 * lg + lp * Rp - lm * Rm)[..., None]
    return S0, S1


def _basis_at_points(mesh, q, w):
    """Values (Nb, Nq, 2) and divergences (Nb, Nq) of every RWG function at all quadrature
    points (zero off its two triangles), times nothing; and the per-point weights."""
    nq = len(_W)
    nb = mesh.n_basis
    F = np.zeros((nb, len(q), 2))
    D = np.zeros((nb, len(q)))
    for n in range(nb):
        for t, v, s in ((mesh.tplus[n], mesh.vplus[n], 1.0), (mesh.tminus[n], mesh.vminus[n], -1.0)):
            sl = slice(t * nq, (t + 1) * nq)
            c = mesh.length[n] / (2 * mesh.area[t])
            F[n, sl] = s * c * (q[sl] - v)
            D[n, sl] = s * 2 * c
    return F, D


def matrices(mesh, frequency):
    """Return Z (complex), and the real energy matrices X_e, X_m, R."""
    w = 2 * np.pi * frequency
    k = w / C0
    q, wq = _quad_points(mesh)
    nq = len(_W)
    nt = len(mesh.tris)
    F, D = _basis_at_points(mesh, q, wq)

    # Source-side integrals over every triangle, at every observation point:
    # J0[m, t] = int_t G,  J1[m, t, :] = int_t G r'.
    dR = np.linalg.norm(q[:, None] - q[None, :], axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        Ks = np.where(dR > 0, (np.exp(-1j * k * dR) - 1) / dR, -1j * k)
    Ksw = (Ks * wq[None, :]).reshape(len(q), nt, nq)
    qt = q.reshape(nt, nq, 2)
    S0, S1 = static_integrals(mesh, q)
    J0 = (S0 + Ksw.sum(axis=2)) / (4 * np.pi)
    smooth1 = np.matmul(Ksw.transpose(1, 0, 2), qt).transpose(1, 0, 2)     # (M, nt, 2)
    J1 = (S1 + q[:, None, :] * S0[..., None] + smooth1) / (4 * np.pi)

    # Per basis: Gf[m, n, :] = int f_n G (at obs point m), Gd[m, n] = int div f_n G.
    nb = mesh.n_basis
    Gf = np.zeros((len(q), nb, 2), complex)
    Gd = np.zeros((len(q), nb), complex)
    for n in range(nb):
        for t, v, s in ((mesh.tplus[n], mesh.vplus[n], 1.0), (mesh.tminus[n], mesh.vminus[n], -1.0)):
            c = mesh.length[n] / (2 * mesh.area[t])
            Gf[:, n] += s * c * (J1[:, t] - v[None] * J0[:, t, None])
            Gd[:, n] += s * 2 * c * J0[:, t]
    Fw = F * wq[None, :, None]
    Dw = D * wq[None, :]
    A = Fw[..., 0] @ Gf[..., 0] + Fw[..., 1] @ Gf[..., 1]
    S = Dw @ Gd
    A, S = 0.5 * (A + A.T), 0.5 * (S + S.T)
    Z = 1j * w * MU0 * A + S / (1j * w * EPS0)

    sk = np.sin(k * dR)
    B1 = Fw[..., 0] @ sk @ Fw[..., 0].T + Fw[..., 1] @ sk @ Fw[..., 1].T
    B2 = Dw @ sk @ Dw.T
    corr = (w * MU0 * k / (8 * np.pi)) * (B1 - B2 / k ** 2)
    Xm = w * MU0 * A.real - corr
    Xe = S.real / (w * EPS0) - corr
    sym = lambda X: 0.5 * (X + X.T)
    return Z, sym(Xe), sym(Xm), sym(Z.real)


def radiated_power(mesh, currents, frequency, n_theta=91, n_phi=180):
    """Far-field power of the RWG current, integrated over the sphere (independent of Z)."""
    k = 2 * np.pi * frequency / C0
    q, wq = _quad_points(mesh)
    F, _ = _basis_at_points(mesh, q, wq)
    J = np.tensordot(currents, F, axes=(0, 0))          # current density at points (complex)
    th = np.linspace(0, np.pi, n_theta)
    ph = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    rx, ry, rz = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
    phase = np.exp(1j * k * (rx[..., None] * q[:, 0] + ry[..., None] * q[:, 1]))
    Nx = phase @ (J[:, 0] * wq)
    Ny = phase @ (J[:, 1] * wq)
    rN = rx * Nx + ry * Ny
    perp2 = np.abs(Nx) ** 2 + np.abs(Ny) ** 2 - np.abs(rN) ** 2
    U = ETA0 * k ** 2 / (32 * np.pi ** 2) * perp2
    integrand = np.trapezoid(U * np.sin(TH), th, axis=0)
    return float(integrand.mean() * 2 * np.pi)


def gap_edges(mesh, x0=0.0, tol=1e-9):
    """Interior edges lying on the line x = x0 (a delta-gap feed across a strip)."""
    a = mesh.points[mesh.edge_nodes[:, 0]]
    b = mesh.points[mesh.edge_nodes[:, 1]]
    return np.where((np.abs(a[:, 0] - x0) < tol) & (np.abs(b[:, 0] - x0) < tol))[0]


def solve_gap(mesh, frequency, x0=0.0, Z=None):
    """Delta-gap feed of 1 V on the edges at x = x0. Returns currents and input impedance."""
    if Z is None:
        Z = matrices(mesh, frequency)[0]
    edges = gap_edges(mesh, x0)
    # orient: positive current flows towards +x through the gap
    sign = np.where(mesh.vplus[edges, 0] < x0, 1.0, -1.0)
    V = np.zeros(mesh.n_basis, complex)
    V[edges] = sign * mesh.length[edges]
    I = np.linalg.solve(Z, V)
    Iin = np.sum(sign * mesh.length[edges] * I[edges])
    return I, 1.0 / Iin


def q_of_current(I, Xe, Xm, R):
    I = np.asarray(I)
    we = np.real(np.conj(I) @ Xe @ I)
    wm = np.real(np.conj(I) @ Xm @ I)
    p = np.real(np.conj(I) @ R @ I)
    return max(we, wm) / p


def q_lower_bound(Xe, Xm, R, n_nu=101):
    """max over nu of min over currents of I^T (nu Xe + (1-nu) Xm) I / I^T R I (dual bound).
    nu values where the combination is not positive definite give no bound and are skipped."""
    best = -np.inf
    best_nu = None
    for nu in np.linspace(0, 1, n_nu):
        X = nu * Xe + (1 - nu) * Xm
        try:
            L = np.linalg.cholesky(X)
        except np.linalg.LinAlgError:
            continue
        Li = np.linalg.inv(L)
        lam = np.linalg.eigvalsh(Li @ R @ Li.T)
        q = 1.0 / lam[-1]
        if q > best:
            best, best_nu = q, nu
    return best, best_nu
