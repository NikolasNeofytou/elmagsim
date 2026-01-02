"""
Simulation orchestrator for FDTD simulations.
Manages time stepping, sources, boundaries, and instrumentation.
"""

import numpy as np
from ..core.grid import Grid
from ..core.fields import Fields
from ..core.materials import Materials
from ..core.kernels_1d import step_1d
from ..core.kernels_2d import step_2d_tmz


class Simulation:
    """
    Main FDTD simulation orchestrator.
    
    Manages the complete simulation workflow:
    - Field arrays and materials
    - Sources and boundary conditions
    - Time stepping and callbacks
    - Data extraction for analysis
    """
    
    def __init__(self, grid, materials=None, boundaries=None):
        """
        Initialize simulation.
        
        Args:
            grid: Grid object defining discretization
            materials: Materials object (default: vacuum)
            boundaries: List of boundary condition objects
        """
        self.grid = grid
        self.fields = Fields(grid)
        self.materials = materials if materials is not None else Materials(grid)
        self.boundaries = boundaries if boundaries is not None else []
        self.sources = []
        self.probes = []
        
        self.time_step = 0
        self.time = 0.0
    
    def add_source(self, source):
        """Add a source to the simulation."""
        self.sources.append(source)
    
    def add_probe(self, probe):
        """Add a probe for data collection."""
        self.probes.append(probe)
    
    def add_boundary(self, boundary):
        """Add a boundary condition."""
        self.boundaries.append(boundary)
    
    def step(self, n_steps=1):
        """
        Advance simulation by n time steps.
        
        Args:
            n_steps: Number of steps to advance
        """
        for _ in range(n_steps):
            # Inject sources
            for source in self.sources:
                source.inject(self.fields, self.time_step, self.grid.dt)
            
            # Time step (choose appropriate kernel based on dimensionality)
            if self.grid.ndim == 1:
                step_1d(self.fields, self.materials, self.grid)
            elif self.grid.ndim == 2:
                step_2d_tmz(self.fields, self.materials, self.grid)
            else:
                raise NotImplementedError("3D kernels not yet implemented")
            
            # Apply boundary conditions
            for boundary in self.boundaries:
                boundary.apply(self.fields)
            
            # Update probes
            for probe in self.probes:
                probe.record(self.fields, self.time)
            
            # Advance time
            self.time_step += 1
            self.time += self.grid.dt
    
    def run(self, total_time=None, total_steps=None, callback=None):
        """
        Run simulation for specified duration.
        
        Args:
            total_time: Total simulation time (alternative to total_steps)
            total_steps: Total number of steps to run
            callback: Function called after each step callback(sim)
        """
        if total_steps is None:
            if total_time is None:
                raise ValueError("Must specify either total_time or total_steps")
            total_steps = int(total_time / self.grid.dt)
        
        for step in range(total_steps):
            self.step(1)
            
            if callback is not None:
                callback(self)
    
    def get_slice(self, plane='z', index=0, component='Ez'):
        """
        Extract 2D slice of field data.
        
        Args:
            plane: 'x', 'y', or 'z' 
            index: Slice index
            component: Field component ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')
            
        Returns:
            2D numpy array
        """
        field_array = getattr(self.fields, component)
        
        if plane == 'x':
            return field_array[index, :, :]
        elif plane == 'y':
            return field_array[:, index, :]
        elif plane == 'z':
            return field_array[:, :, index]
        else:
            raise ValueError(f"Invalid plane: {plane}")
    
    def get_1d_data(self, component='Ey'):
        """Get 1D field data (for 1D simulations)."""
        field_array = getattr(self.fields, component)
        return field_array[:, 0, 0]
    
    def get_energy(self):
        """Get total electromagnetic energy."""
        return self.fields.energy(self.materials.eps_r, self.materials.mu_r)
    
    def reset(self):
        """Reset simulation to initial state."""
        self.fields.zero()
        self.time_step = 0
        self.time = 0.0
        for probe in self.probes:
            probe.reset()
    
    def __repr__(self):
        return f"Simulation({self.grid}, step={self.time_step}, t={self.time:.2e}s)"


class Probe:
    """
    Field probe for data collection.
    
    Records field values at specific points over time.
    """
    
    def __init__(self, position, component, name=None):
        """
        Initialize probe.
        
        Args:
            position: (i, j, k) grid position
            component: Field component to record
            name: Optional probe name
        """
        self.position = position
        self.component = component
        self.name = name if name is not None else f"{component}@{position}"
        
        self.times = []
        self.values = []
    
    def record(self, fields, time):
        """Record current field value."""
        field_array = getattr(fields, self.component)
        value = field_array[self.position]
        
        self.times.append(time)
        self.values.append(value)
    
    def get_data(self):
        """Get recorded time series as (times, values) arrays."""
        return np.array(self.times), np.array(self.values)
    
    def reset(self):
        """Clear recorded data."""
        self.times.clear()
        self.values.clear()
    
    def __repr__(self):
        return f"Probe({self.name}, {len(self.times)} samples)"