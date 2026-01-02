"""
Field arrays for FDTD simulations.
Stores electric and magnetic field components on Yee grid.
"""

import numpy as np
from .grid import Grid


class Fields:
    """
    Electric and magnetic field arrays on Yee lattice.
    
    In the Yee scheme, E and H components are staggered in both
    space and time for second-order accuracy.
    
    Attributes:
        Ex, Ey, Ez: Electric field components (V/m)
        Hx, Hy, Hz: Magnetic field components (A/m)
    """
    
    def __init__(self, grid: Grid, dtype=np.float32):
        """
        Initialize field arrays with zeros.
        
        Args:
            grid: Grid object defining discretization
            dtype: Data type for arrays (default float32 for performance)
        """
        self.grid = grid
        self.dtype = dtype
        shape = grid.shape
        
        # Electric field components
        self.Ex = np.zeros(shape, dtype=dtype)
        self.Ey = np.zeros(shape, dtype=dtype)
        self.Ez = np.zeros(shape, dtype=dtype)
        
        # Magnetic field components
        self.Hx = np.zeros(shape, dtype=dtype)
        self.Hy = np.zeros(shape, dtype=dtype)
        self.Hz = np.zeros(shape, dtype=dtype)
    
    def zero(self):
        """Reset all field components to zero."""
        self.Ex.fill(0)
        self.Ey.fill(0)
        self.Ez.fill(0)
        self.Hx.fill(0)
        self.Hy.fill(0)
        self.Hz.fill(0)
    
    def energy(self, eps_r=None, mu_r=None):
        """
        Compute total electromagnetic energy in the grid.
        
        U = (1/2) * integral[ eps0*eps_r*|E|^2 + mu0*mu_r*|H|^2 ] dV
        
        Args:
            eps_r: Relative permittivity array (default 1.0)
            mu_r: Relative permeability array (default 1.0)
            
        Returns:
            Total energy in Joules
        """
        from .constants import EPS0, MU0
        
        if eps_r is None:
            eps_r = 1.0
        if mu_r is None:
            mu_r = 1.0
            
        # Energy densities
        u_e = 0.5 * EPS0 * eps_r * (self.Ex**2 + self.Ey**2 + self.Ez**2)
        u_h = 0.5 * MU0 * mu_r * (self.Hx**2 + self.Hy**2 + self.Hz**2)
        
        # Integrate over volume
        dV = self.grid.dx * self.grid.dy * self.grid.dz
        return np.sum(u_e + u_h) * dV
    
    def max_field(self):
        """Return maximum absolute field value across all components."""
        return max(
            np.abs(self.Ex).max(),
            np.abs(self.Ey).max(),
            np.abs(self.Ez).max(),
            np.abs(self.Hx).max(),
            np.abs(self.Hy).max(),
            np.abs(self.Hz).max(),
        )
    
    def __repr__(self):
        return f"Fields(shape={self.grid.shape}, max_E={self.max_field():.2e})"
