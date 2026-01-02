#!/usr/bin/env python3
"""Test the exact calling pattern from debug_2d.py to find instability."""

import sys
sys.path.append('src')

import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields  
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_2d import step_2d_tmz

def test_debug_pattern():
    """Exactly replicate debug_2d.py to find the instability source."""
    
    # Same parameters as debug_2d.py
    grid = Grid(nx=10, ny=10, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.1)
    fields = Fields(grid)
    materials = Materials(grid)

    print(f"Grid: {grid}")
    print(f"CFL: {grid.cfl}")
    print(f"Materials eps_r shape: {materials.eps_r.shape}")
    print(f"Materials mu_r shape: {materials.mu_r.shape}")
    print(f"Materials sigma shape: {materials.sigma.shape}")

    # Initialize with tiny pulse (same as debug_2d.py)
    fields.Hz[5, 5, 0] = 0.01
    print(f"Initial max field: {fields.max_field()}")

    # Check material values at the initialization point
    print(f"eps_r[5,5,0] = {materials.eps_r[5, 5, 0]}")
    print(f"mu_r[5,5,0] = {materials.mu_r[5, 5, 0]}")
    print(f"sigma[5,5,0] = {materials.sigma[5, 5, 0]}")

    # Run with the exact same kernel call as debug_2d.py
    for step in range(10):
        step_2d_tmz(fields, materials, grid)
        max_field = fields.max_field()
        max_ex = np.abs(fields.Ex[:, :, 0]).max() 
        max_ey = np.abs(fields.Ey[:, :, 0]).max()
        max_hz = np.abs(fields.Hz[:, :, 0]).max()
        print(f"Step {step}: max_field={max_field:.2e}, Ex={max_ex:.2e}, Ey={max_ey:.2e}, Hz={max_hz:.2e}")

        if not np.isfinite(max_field):
            print("Fields became non-finite!")
            break
            
        if max_field > 1000:
            print("Fields exploded!")
            break

if __name__ == "__main__":
    test_debug_pattern()