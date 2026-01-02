"""
Boundary conditions for FDTD simulations.
PEC (Perfect Electric Conductor), PMC (Perfect Magnetic Conductor),
and periodic boundaries. PML comes later.
"""

import numpy as np


class BoundaryCondition:
    """Base class for boundary conditions."""
    
    def apply(self, fields):
        """Apply boundary condition to fields."""
        raise NotImplementedError


class PEC(BoundaryCondition):
    """
    Perfect Electric Conductor boundary.
    Enforces tangential E = 0 at boundary.
    """
    
    def __init__(self, faces='all'):
        """
        Args:
            faces: Which faces to apply PEC ('all', or list like ['xmin', 'xmax'])
        """
        self.faces = faces
    
    def apply(self, fields):
        """Set tangential E components to zero at PEC boundaries."""
        grid = fields.grid
        
        if self.faces == 'all' or 'xmin' in self.faces:
            fields.Ey[0, :, :] = 0
            fields.Ez[0, :, :] = 0
        
        if self.faces == 'all' or 'xmax' in self.faces:
            fields.Ey[-1, :, :] = 0
            fields.Ez[-1, :, :] = 0
        
        if grid.ny > 1:
            if self.faces == 'all' or 'ymin' in self.faces:
                fields.Ex[:, 0, :] = 0
                fields.Ez[:, 0, :] = 0
            
            if self.faces == 'all' or 'ymax' in self.faces:
                fields.Ex[:, -1, :] = 0
                fields.Ez[:, -1, :] = 0
        
        if grid.nz > 1:
            if self.faces == 'all' or 'zmin' in self.faces:
                fields.Ex[:, :, 0] = 0
                fields.Ey[:, :, 0] = 0
            
            if self.faces == 'all' or 'zmax' in self.faces:
                fields.Ex[:, :, -1] = 0
                fields.Ey[:, :, -1] = 0


class PMC(BoundaryCondition):
    """
    Perfect Magnetic Conductor boundary.
    Enforces tangential H = 0 at boundary.
    """
    
    def __init__(self, faces='all'):
        """
        Args:
            faces: Which faces to apply PMC ('all', or list like ['xmin', 'xmax'])
        """
        self.faces = faces
    
    def apply(self, fields):
        """Set tangential H components to zero at PMC boundaries."""
        grid = fields.grid
        
        if self.faces == 'all' or 'xmin' in self.faces:
            fields.Hy[0, :, :] = 0
            fields.Hz[0, :, :] = 0
        
        if self.faces == 'all' or 'xmax' in self.faces:
            fields.Hy[-1, :, :] = 0
            fields.Hz[-1, :, :] = 0
        
        if grid.ny > 1:
            if self.faces == 'all' or 'ymin' in self.faces:
                fields.Hx[:, 0, :] = 0
                fields.Hz[:, 0, :] = 0
            
            if self.faces == 'all' or 'ymax' in self.faces:
                fields.Hx[:, -1, :] = 0
                fields.Hz[:, -1, :] = 0
        
        if grid.nz > 1:
            if self.faces == 'all' or 'zmin' in self.faces:
                fields.Hx[:, :, 0] = 0
                fields.Hy[:, :, 0] = 0
            
            if self.faces == 'all' or 'zmax' in self.faces:
                fields.Hx[:, :, -1] = 0
                fields.Hy[:, :, -1] = 0


class Periodic(BoundaryCondition):
    """
    Periodic boundary conditions.
    Wraps fields from one side to the other.
    """
    
    def __init__(self, axes='xy'):
        """
        Args:
            axes: Which axes to make periodic (e.g., 'x', 'xy', 'xyz')
        """
        self.axes = axes
    
    def apply(self, fields):
        """Copy boundary values to opposite side for periodic wrapping."""
        # Simplified - full implementation needs careful handling of Yee staggering
        if 'x' in self.axes and fields.grid.nx > 2:
            # Wrap x-direction
            for field in [fields.Ex, fields.Ey, fields.Ez, fields.Hx, fields.Hy, fields.Hz]:
                field[-1, :, :] = field[1, :, :]
                field[0, :, :] = field[-2, :, :]
        
        if 'y' in self.axes and fields.grid.ny > 2:
            # Wrap y-direction
            for field in [fields.Ex, fields.Ey, fields.Ez, fields.Hx, fields.Hy, fields.Hz]:
                field[:, -1, :] = field[:, 1, :]
                field[:, 0, :] = field[:, -2, :]
        
        if 'z' in self.axes and fields.grid.nz > 2:
            # Wrap z-direction
            for field in [fields.Ex, fields.Ey, fields.Ez, fields.Hx, fields.Hy, fields.Hz]:
                field[:, :, -1] = field[:, :, 1]
                field[:, :, 0] = field[:, :, -2]
