"""
2D FDTD kernels for electromagnetic simulation.
Proper Yee grid implementation with forward differences.
"""

import numpy as np
from .constants import MU0, EPS0, C0

def update_h_2d_tmz_reference(Hz, Ex, Ey, dx, dy, dt, mu_r=1.0):
    """
    2D TMz H-field update using proper Yee grid.
    
    ∂Hz/∂t = -(1/μ₀) * (∂Ey/∂x - ∂Ex/∂y)
    
    Yee grid positions:
    - Hz[i,j] at (i,j)
    - Ex[i,j] at (i,j+1/2) 
    - Ey[i,j] at (i+1/2,j)
    
    Forward differences:
    ∂Ey/∂x ≈ (Ey[i+1,j] - Ey[i,j])/dx
    ∂Ex/∂y ≈ (Ex[i,j+1] - Ex[i,j])/dy
    """
    nx, ny = Hz.shape
    
    if np.isscalar(mu_r):
        c_h = dt / (MU0 * mu_r)
        for i in range(nx-1):
            for j in range(ny-1):
                curl_e = (Ey[i+1, j] - Ey[i, j]) / dx - (Ex[i, j+1] - Ex[i, j]) / dy
                Hz[i, j] -= c_h * curl_e
    else:
        for i in range(nx-1):
            for j in range(ny-1):
                c_h_ij = dt / (MU0 * mu_r[i, j])
                curl_e = (Ey[i+1, j] - Ey[i, j]) / dx - (Ex[i, j+1] - Ex[i, j]) / dy
                Hz[i, j] -= c_h_ij * curl_e

def update_e_2d_tmz_reference(Ex, Ey, Hz, dx, dy, dt, eps_r=1.0, sigma=0.0):
    """
    2D TMz E-field update using proper Yee grid.
    
    ∂Ex/∂t = (1/ε₀) * ∂Hz/∂y - (σ/ε₀) * Ex
    ∂Ey/∂t = -(1/ε₀) * ∂Hz/∂x - (σ/ε₀) * Ey
    
    Backward differences for E-field update:
    ∂Hz/∂y ≈ (Hz[i,j] - Hz[i,j-1])/dy  for Ex at (i,j+1/2)
    ∂Hz/∂x ≈ (Hz[i,j] - Hz[i-1,j])/dx  for Ey at (i+1/2,j)
    """
    nx, ny = Ex.shape
    
    if np.isscalar(eps_r) and np.isscalar(sigma):
        eps = EPS0 * eps_r
        ca = (1 - 0.5 * sigma * dt / eps) / (1 + 0.5 * sigma * dt / eps)
        cb = (dt / eps) / (1 + 0.5 * sigma * dt / eps)
        
        # Update Ex: ∂Ex/∂t = (1/ε) * ∂Hz/∂y
        for i in range(nx):
            for j in range(1, ny):
                curl_h = (Hz[i, j] - Hz[i, j-1]) / dy
                Ex[i, j] = ca * Ex[i, j] + cb * curl_h
        
        # Update Ey: ∂Ey/∂t = -(1/ε) * ∂Hz/∂x
        for i in range(1, nx):
            for j in range(ny):
                curl_h = -(Hz[i, j] - Hz[i-1, j]) / dx
                Ey[i, j] = ca * Ey[i, j] + cb * curl_h
    else:
        # Per-cell material properties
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