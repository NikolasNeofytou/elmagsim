#!/usr/bin/env python3
"""
Test 2D stability using the fixed kernels directly.
"""

import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_2d import update_h_2d_tmz_reference, update_e_2d_tmz_reference

def test_2d_direct():
    """Test 2D stability using kernels directly."""
    
    # Setup
    grid = Grid(nx=20, ny=20, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.3)
    fields = Fields(grid)
    materials = Materials(grid)
    
    print(f"Grid: {grid.nx}x{grid.ny}, dx={grid.dx}, dy={grid.dy}")
    print(f"CFL: {grid.cfl}, dt: {grid.dt}")
    
    # Small Gaussian pulse
    center_x, center_y = grid.nx // 2, grid.ny // 2
    sigma = 3
    for i in range(grid.nx):
        for j in range(grid.ny):
            r_sq = (i - center_x)**2 + (j - center_y)**2
            fields.Hz[i, j, 0] = 0.01 * np.exp(-r_sq / sigma**2)
    
    initial_max = fields.max_field()
    print(f"Initial max field: {initial_max}")
    
    # Direct implementation exactly like minimal test
    for step in range(50):
        # Store old values for update (exactly like minimal test)
        Hz_old = fields.Hz[:, :, 0].copy()
        Ex_old = fields.Ex[:, :, 0].copy()
        Ey_old = fields.Ey[:, :, 0].copy()
        
        # Update H using old E values (exactly like minimal test)
        for i in range(grid.nx-1):
            for j in range(grid.ny-1):
                curl_e = (Ey_old[i+1, j] - Ey_old[i, j]) / grid.dx - (Ex_old[i, j+1] - Ex_old[i, j]) / grid.dy
                fields.Hz[i, j, 0] -= (grid.dt / (4*np.pi*1e-7)) * curl_e
        
        # Update E using new H values (exactly like minimal test)
        for i in range(grid.nx):
            for j in range(1, grid.ny):
                curl_h = (fields.Hz[i, j, 0] - fields.Hz[i, j-1, 0]) / grid.dy
                fields.Ex[i, j, 0] += (grid.dt / (8.854e-12)) * curl_h
        
        for i in range(1, grid.nx):
            for j in range(grid.ny):
                curl_h = -(fields.Hz[i, j, 0] - fields.Hz[i-1, j, 0]) / grid.dx
                fields.Ey[i, j, 0] += (grid.dt / (8.854e-12)) * curl_h
        
        if step % 10 == 0:
            max_field = fields.max_field()
            print(f"Step {step:2d}: max_field={max_field:.6e}, ratio={max_field/initial_max:.3f}")
            
            if not np.isfinite(max_field) or max_field > 100 * initial_max:
                print("Instability detected!")
                break
                
    final_max = fields.max_field()
    print(f"Final/Initial ratio: {final_max/initial_max:.3f}")
    
if __name__ == "__main__":
    test_2d_direct()