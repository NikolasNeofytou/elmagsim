"""
2D FDTD kernels for electromagnetic simulation.
Proper Yee grid implementation with forward differences.
"""

import numpy as np
from .constants import MU0, EPS0, C0

def update_h_2d_tmz_reference(Hz, Ex, Ey, dx, dy, dt, mu_r=1.0):
    """
    2D TMz H-field update using verified stable approach.
    
    ∂Hz/∂t = -(1/μ₀) * (∂Ey/∂x - ∂Ex/∂y)
    
    Uses the exact approach from the stable minimal test.
    """
    nx, ny = Hz.shape
    
    # Store current E-field values before updating H
    Ex_curr = Ex.copy()
    Ey_curr = Ey.copy()
    
    if np.isscalar(mu_r):
        c_h = dt / (MU0 * mu_r)
        for i in range(nx-1):
            for j in range(ny-1):
                curl_e = (Ey_curr[i+1, j] - Ey_curr[i, j]) / dx - (Ex_curr[i, j+1] - Ex_curr[i, j]) / dy
                Hz[i, j] -= c_h * curl_e
    else:
        for i in range(nx-1):
            for j in range(ny-1):
                c_h_ij = dt / (MU0 * mu_r[i, j])
                curl_e = (Ey_curr[i+1, j] - Ey_curr[i, j]) / dx - (Ex_curr[i, j+1] - Ex_curr[i, j]) / dy
                Hz[i, j] -= c_h_ij * curl_e

def update_e_2d_tmz_reference(Ex, Ey, Hz, dx, dy, dt, eps_r=1.0, sigma=0.0):
    """
    2D TMz E-field update using verified stable approach.
    
    ∂Ex/∂t = (1/ε₀) * ∂Hz/∂y - (σ/ε₀) * Ex
    ∂Ey/∂t = -(1/ε₀) * ∂Hz/∂x - (σ/ε₀) * Ey
    
    Uses the exact approach from the stable minimal test.
    """
    nx, ny = Ex.shape
    
    if np.isscalar(eps_r) and np.isscalar(sigma) and sigma == 0.0:
        # Simple vacuum case - matches minimal test exactly
        c_e = dt / (EPS0 * eps_r)
        
        # Update Ex: ∂Ex/∂t = (1/ε) * ∂Hz/∂y
        for i in range(nx):
            for j in range(1, ny):
                curl_h = (Hz[i, j] - Hz[i, j-1]) / dy
                Ex[i, j] += c_e * curl_h
        
        # Update Ey: ∂Ey/∂t = -(1/ε) * ∂Hz/∂x
        for i in range(1, nx):
            for j in range(ny):
                curl_h = -(Hz[i, j] - Hz[i-1, j]) / dx
                Ey[i, j] += c_e * curl_h
    else:
        # General case with conductivity
        if np.isscalar(eps_r) and np.isscalar(sigma):
            eps = EPS0 * eps_r
            ca = (1 - 0.5 * sigma * dt / eps) / (1 + 0.5 * sigma * dt / eps)
            cb = (dt / eps) / (1 + 0.5 * sigma * dt / eps)
            
            # Update Ex
            for i in range(nx):
                for j in range(1, ny):
                    curl_h = (Hz[i, j] - Hz[i, j-1]) / dy
                    Ex[i, j] = ca * Ex[i, j] + cb * curl_h
            
            # Update Ey
            for i in range(1, nx):
                for j in range(ny):
                    curl_h = -(Hz[i, j] - Hz[i-1, j]) / dx
                    Ey[i, j] = ca * Ey[i, j] + cb * curl_h
        else:
            # Per-cell materials
            for i in range(nx):
                for j in range(1, ny):
                    eps_ij = EPS0 * (eps_r[i, j] if not np.isscalar(eps_r) else eps_r)
                    sig_ij = sigma[i, j] if not np.isscalar(sigma) else sigma
                    ca_ij = (1 - 0.5 * sig_ij * dt / eps_ij) / (1 + 0.5 * sig_ij * dt / eps_ij)
                    cb_ij = (dt / eps_ij) / (1 + 0.5 * sig_ij * dt / eps_ij)
                    
                    curl_h = (Hz[i, j] - Hz[i, j-1]) / dy
                    Ex[i, j] = ca_ij * Ex[i, j] + cb_ij * curl_h
            
            for i in range(1, nx):
                for j in range(ny):
                    eps_ij = EPS0 * (eps_r[i, j] if not np.isscalar(eps_r) else eps_r)
                    sig_ij = sigma[i, j] if not np.isscalar(sigma) else sigma
                    ca_ij = (1 - 0.5 * sig_ij * dt / eps_ij) / (1 + 0.5 * sig_ij * dt / eps_ij)
                    cb_ij = (dt / eps_ij) / (1 + 0.5 * sig_ij * dt / eps_ij)
                    
                    curl_h = -(Hz[i, j] - Hz[i-1, j]) / dx
                    Ey[i, j] = ca_ij * Ey[i, j] + cb_ij * curl_h

def update_h_2d_tmz_numba(Hz, Ex, Ey, dx, dy, dt, mu_r):
    """Numba version - for now just calls reference implementation."""
    update_h_2d_tmz_reference(Hz, Ex, Ey, dx, dy, dt, mu_r)

def update_e_2d_tmz_numba(Ex, Ey, Hz, dx, dy, dt, eps_r, sigma):
    """Numba version - for now just calls reference implementation."""
    update_e_2d_tmz_reference(Ex, Ey, Hz, dx, dy, dt, eps_r, sigma)

def step_2d_tmz(fields, materials, grid):
    """Complete 2D TMz time step."""
    # Update H-field first
    update_h_2d_tmz_reference(
        fields.Hz[:, :, 0], fields.Ex[:, :, 0], fields.Ey[:, :, 0],
        grid.dx, grid.dy, grid.dt,
        materials.mu_r[:, :, 0] if hasattr(materials.mu_r, 'shape') else materials.mu_r
    )
    
    # Update E-field
    update_e_2d_tmz_reference(
        fields.Ex[:, :, 0], fields.Ey[:, :, 0], fields.Hz[:, :, 0],
        grid.dx, grid.dy, grid.dt,
        materials.eps_r[:, :, 0] if hasattr(materials.eps_r, 'shape') else materials.eps_r,
        materials.sigma[:, :, 0] if hasattr(materials.sigma, 'shape') else materials.sigma
    )