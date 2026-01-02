"""Debug the 2D TMz kernel for instability."""

import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields  
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_2d import step_2d_tmz, update_h_2d_tmz_reference, update_e_2d_tmz_reference

# Create minimal test case
grid = Grid(nx=10, ny=10, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.1)
fields = Fields(grid)
materials = Materials(grid)

print(f"Grid: {grid}")
print(f"CFL: {grid.cfl}")

# Initialize with tiny pulse
fields.Hz[5, 5, 0] = 0.01  # Small initial condition
print(f"Initial max field: {fields.max_field()}")

# Run just a few steps and monitor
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