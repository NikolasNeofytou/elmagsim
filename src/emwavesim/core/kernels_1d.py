"""
1D FDTD update kernels.
Reference and Numba-accelerated versions for validation.
"""

import numpy as np
from .constants import C0, EPS0, MU0


def update_h_1d_reference(Hz, Ey, dx, dt, mu_r=1.0):
    """
    1D H-field update (reference implementation).
    
    Yee scheme: Hz is offset by dx/2 from Ey in space and dt/2 in time.
    
    dHz/dt = -(1/mu) * dEy/dx
    
    Args:
        Hz: Magnetic field array (modified in place)
        Ey: Electric field array
        dx: Spatial step
        dt: Time step
        mu_r: Relative permeability (scalar or array)
    """
    nx = len(Hz)

    # Handle scalar or array mu_r
    if np.isscalar(mu_r):
        c_h = dt / (MU0 * mu_r * dx)
        for i in range(nx - 1):
            Hz[i] += c_h * (Ey[i] - Ey[i + 1])
    else:
        for i in range(nx - 1):
            c_h_i = dt / (MU0 * mu_r[i] * dx)
            Hz[i] += c_h_i * (Ey[i] - Ey[i + 1])


def update_e_1d_reference(Ey, Hz, dx, dt, eps_r=1.0, sigma=0.0):
    """
    1D E-field update (reference implementation).
    
    dEy/dt = (1/eps) * dHz/dx - (sigma/eps) * Ey
    
    Args:
        Ey: Electric field array (modified in place)
        Hz: Magnetic field array
        dx: Spatial step
        dt: Time step
        eps_r: Relative permittivity (scalar or array)
        sigma: Conductivity (scalar or array)
    """
    nx = len(Ey)

    # Handle scalar or array eps_r/sigma
    if np.isscalar(eps_r) and np.isscalar(sigma):
        eps = EPS0 * eps_r
        ca = (1 - 0.5 * sigma * dt / eps) / (1 + 0.5 * sigma * dt / eps)
        cb = (dt / eps) / (1 + 0.5 * sigma * dt / eps) / dx
        for i in range(1, nx):
            Ey[i] = ca * Ey[i] + cb * (Hz[i - 1] - Hz[i])
    else:
        for i in range(1, nx):
            eps_i = EPS0 * (eps_r[i] if not np.isscalar(eps_r) else eps_r)
            sig_i = sigma[i] if not np.isscalar(sigma) else sigma
            ca_i = (1 - 0.5 * sig_i * dt / eps_i) / (1 + 0.5 * sig_i * dt / eps_i)
            cb_i = (dt / eps_i) / (1 + 0.5 * sig_i * dt / eps_i) / dx
            Ey[i] = ca_i * Ey[i] + cb_i * (Hz[i - 1] - Hz[i])


def update_h_1d_numba(Hz, Ey, dx, dt, mu_r):
    """
    1D H-field update (placeholder for Numba-accelerated).
    Keeps same behavior/signature as reference implementation.
    """
    nx = len(Hz)
    if np.isscalar(mu_r):
        c_h = dt / (MU0 * mu_r * dx)
        for i in range(nx - 1):
            Hz[i] += c_h * (Ey[i] - Ey[i + 1])
    else:
        for i in range(nx - 1):
            c_h_i = dt / (MU0 * mu_r[i] * dx)
            Hz[i] += c_h_i * (Ey[i] - Ey[i + 1])


def update_e_1d_numba(Ey, Hz, dx, dt, eps_r, sigma):
    """
    1D E-field update (placeholder for Numba-accelerated).
    Keeps same behavior/signature as reference implementation.
    """
    nx = len(Ey)
    if np.isscalar(eps_r) and np.isscalar(sigma):
        eps = EPS0 * eps_r
        ca = (1 - 0.5 * sigma * dt / eps) / (1 + 0.5 * sigma * dt / eps)
        cb = (dt / eps) / (1 + 0.5 * sigma * dt / eps) / dx
        for i in range(1, nx):
            Ey[i] = ca * Ey[i] + cb * (Hz[i - 1] - Hz[i])
    else:
        for i in range(1, nx):
            eps_i = EPS0 * (eps_r[i] if not np.isscalar(eps_r) else eps_r)
            sig_i = sigma[i] if not np.isscalar(sigma) else sigma
            ca_i = (1 - 0.5 * sig_i * dt / eps_i) / (1 + 0.5 * sig_i * dt / eps_i)
            cb_i = (dt / eps_i) / (1 + 0.5 * sig_i * dt / eps_i) / dx
            Ey[i] = ca_i * Ey[i] + cb_i * (Hz[i - 1] - Hz[i])


def step_1d(fields, materials, grid, use_numba=True):
    """
    Complete 1D FDTD time step: update H then E.
    
    Args:
        fields: Fields object
        materials: Materials object
        grid: Grid object
        use_numba: Use accelerated kernel if True
    """
    if use_numba:
        update_h_1d_numba(fields.Hz[:, 0, 0], fields.Ey[:, 0, 0], 
                         grid.dx, grid.dt, materials.mu_r[:, 0, 0])
        update_e_1d_numba(fields.Ey[:, 0, 0], fields.Hz[:, 0, 0],
                         grid.dx, grid.dt, materials.eps_r[:, 0, 0], 
                         materials.sigma[:, 0, 0])
    else:
        update_h_1d_reference(fields.Hz[:, 0, 0], fields.Ey[:, 0, 0],
                             grid.dx, grid.dt, materials.mu_r[:, 0, 0])
        update_e_1d_reference(fields.Ey[:, 0, 0], fields.Hz[:, 0, 0],
                             grid.dx, grid.dt, materials.eps_r[:, 0, 0],
                             materials.sigma[:, 0, 0])
