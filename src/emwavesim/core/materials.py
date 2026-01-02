"""
Material properties for FDTD simulations.
Stores relative permittivity, permeability, and conductivity.
"""

import numpy as np
from .grid import Grid


class Materials:
    """
    Material properties on the grid.
    
    Stores spatially-varying material parameters:
    - eps_r: Relative permittivity (dimensionless)
    - mu_r: Relative permeability (dimensionless)
    - sigma: Electric conductivity (S/m)
    """
    
    def __init__(self, grid: Grid, dtype=np.float32):
        """
        Initialize materials with vacuum properties.
        
        Args:
            grid: Grid object defining discretization
            dtype: Data type for arrays
        """
        self.grid = grid
        self.dtype = dtype
        shape = grid.shape
        
        # Relative permittivity (default = 1 for vacuum)
        self.eps_r = np.ones(shape, dtype=dtype)
        
        # Relative permeability (default = 1 for vacuum)
        self.mu_r = np.ones(shape, dtype=dtype)
        
        # Conductivity (default = 0 for vacuum)
        self.sigma = np.zeros(shape, dtype=dtype)
    
    def add_box(self, imin, imax, jmin=None, jmax=None, kmin=None, kmax=None,
                eps_r=1.0, mu_r=1.0, sigma=0.0):
        """
        Add a rectangular material region.
        
        Args:
            imin, imax: Index range in x direction [imin:imax]
            jmin, jmax: Index range in y direction (None = full extent)
            kmin, kmax: Index range in z direction (None = full extent)
            eps_r: Relative permittivity
            mu_r: Relative permeability
            sigma: Conductivity (S/m)
        """
        # Default to full extent in unused dimensions
        if jmin is None:
            jmin = 0
        if jmax is None:
            jmax = self.grid.ny
        if kmin is None:
            kmin = 0
        if kmax is None:
            kmax = self.grid.nz
            
        # Set material properties
        self.eps_r[imin:imax, jmin:jmax, kmin:kmax] = eps_r
        self.mu_r[imin:imax, jmin:jmax, kmin:kmax] = mu_r
        self.sigma[imin:imax, jmin:jmax, kmin:kmax] = sigma
    
    def add_sphere(self, center, radius, eps_r=1.0, mu_r=1.0, sigma=0.0):
        """
        Add a spherical material region.
        
        Args:
            center: (x, y, z) center coordinates in grid indices
            radius: Radius in grid cells
            eps_r: Relative permittivity
            mu_r: Relative permeability
            sigma: Conductivity (S/m)
        """
        cx, cy, cz = center
        nx, ny, nz = self.grid.shape
        
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    dist_sq = (i - cx)**2 + (j - cy)**2 + (k - cz)**2
                    if dist_sq <= radius**2:
                        self.eps_r[i, j, k] = eps_r
                        self.mu_r[i, j, k] = mu_r
                        self.sigma[i, j, k] = sigma
    
    def is_vacuum(self):
        """Check if entire domain is vacuum."""
        return (np.allclose(self.eps_r, 1.0) and 
                np.allclose(self.mu_r, 1.0) and 
                np.allclose(self.sigma, 0.0))
    
    def __repr__(self):
        return (
            f"Materials(eps_r: {self.eps_r.min():.2f}-{self.eps_r.max():.2f}, "
            f"sigma: {self.sigma.min():.2e}-{self.sigma.max():.2e})"
        )
