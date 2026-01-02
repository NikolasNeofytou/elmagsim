"""
Grid definition for FDTD simulations.
Stores discretization parameters and enforces CFL condition.
"""

import numpy as np
from .constants import C0, CFL_SAFETY


class Grid:
    """
    Yee grid for FDTD simulation.
    
    Attributes:
        nx, ny, nz: Number of grid cells in each direction (1 for unused dimensions)
        dx, dy, dz: Spatial step sizes (m)
        dt: Time step (s)
        cfl: CFL number (should be < 1/sqrt(ndim) for stability)
        ndim: Number of active dimensions (1, 2, or 3)
    """
    
    def __init__(self, nx=1, ny=1, nz=1, dx=1e-3, dy=None, dz=None, 
                 dt=None, cfl_factor=CFL_SAFETY):
        """
        Initialize grid with spatial discretization.
        
        Args:
            nx, ny, nz: Grid dimensions (use 1 for lower-dimensional sims)
            dx, dy, dz: Cell sizes (default dy=dx, dz=dx)
            dt: Time step (auto-computed from CFL if None)
            cfl_factor: CFL safety factor (default 0.9)
        """
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        self.dx = dx
        self.dy = dy if dy is not None else dx
        self.dz = dz if dz is not None else dx
        
        # Determine dimensionality
        self.ndim = sum([nx > 1, ny > 1, nz > 1])
        
        # Compute stable time step from CFL condition
        if dt is None:
            self.dt = self._compute_stable_dt(cfl_factor)
        else:
            self.dt = dt
            
        # Store actual CFL number
        self.cfl = self._compute_cfl()
        
        # Validate stability
        cfl_limit = 1.0 / np.sqrt(self.ndim) if self.ndim > 0 else 1.0
        if self.cfl > cfl_limit:
            raise ValueError(
                f"CFL={self.cfl:.3f} exceeds stability limit {cfl_limit:.3f} "
                f"for {self.ndim}D simulation"
            )
    
    def _compute_stable_dt(self, cfl_factor):
        """Compute maximum stable time step from CFL condition."""
        if self.ndim == 0:
            return 1e-12
        
        inv_dx_sq = 0.0
        if self.nx > 1:
            inv_dx_sq += 1.0 / self.dx**2
        if self.ny > 1:
            inv_dx_sq += 1.0 / self.dy**2
        if self.nz > 1:
            inv_dx_sq += 1.0 / self.dz**2
            
        dt_max = 1.0 / (C0 * np.sqrt(inv_dx_sq))
        return cfl_factor * dt_max
    
    def _compute_cfl(self):
        """Compute CFL number for current discretization."""
        if self.ndim == 0:
            return 0.0
            
        inv_dx_sq = 0.0
        if self.nx > 1:
            inv_dx_sq += 1.0 / self.dx**2
        if self.ny > 1:
            inv_dx_sq += 1.0 / self.dy**2
        if self.nz > 1:
            inv_dx_sq += 1.0 / self.dz**2
            
        return C0 * self.dt * np.sqrt(inv_dx_sq)
    
    @property
    def shape(self):
        """Return grid shape as tuple."""
        return (self.nx, self.ny, self.nz)
    
    @property
    def size(self):
        """Return total number of grid cells."""
        return self.nx * self.ny * self.nz
    
    @property
    def extent(self):
        """Return physical extent (Lx, Ly, Lz) in meters."""
        return (self.nx * self.dx, self.ny * self.dy, self.nz * self.dz)
    
    def __repr__(self):
        return (
            f"Grid({self.ndim}D: {self.nx}×{self.ny}×{self.nz}, "
            f"dx={self.dx:.2e}m, dt={self.dt:.2e}s, CFL={self.cfl:.3f})"
        )
