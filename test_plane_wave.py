#!/usr/bin/env python3
"""
Test 2D FDTD stability analytically using plane wave solution.
"""

import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_2d import step_2d_tmz

def test_plane_wave():
    """Test with analytical plane wave solution."""
    
    # Small grid
    nx, ny = 20, 20
    grid = Grid(nx=nx, ny=ny, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.5)
    fields = Fields(grid)
    materials = Materials(grid)
    
    print(f"Grid: dx={grid.dx}, dy={grid.dy}, dt={grid.dt}")
    print(f"CFL condition: c*dt/dx = {3e8 * grid.dt / grid.dx:.3f} (should be < 1)")
    
    # Initialize plane wave: k = (kx, ky), ω = c*|k|
    kx = 2*np.pi / (5 * grid.dx)  # 5-cell wavelength in x
    ky = 2*np.pi / (10 * grid.dy)  # 10-cell wavelength in y
    k_mag = np.sqrt(kx**2 + ky**2)
    omega = 3e8 * k_mag
    
    print(f"kx={kx:.3f}, ky={ky:.3f}, ω={omega:.3e}")
    
    # Initial conditions for plane wave
    for i in range(nx):
        for j in range(ny):
            x = i * grid.dx
            y = j * grid.dy
            phase = kx * x + ky * y
            
            # For TMz mode plane wave:
            # Hz = A * cos(kx*x + ky*y)
            # Ex = (A * ky / (ω*ε₀)) * sin(kx*x + ky*y) 
            # Ey = -(A * kx / (ω*ε₀)) * sin(kx*x + ky*y)
            
            A = 0.01  # Small amplitude
            fields.Hz[i, j, 0] = A * np.cos(phase)
            fields.Ex[i, j, 0] = (A * ky / (omega * 8.854e-12)) * np.sin(phase)
            fields.Ey[i, j, 0] = -(A * kx / (omega * 8.854e-12)) * np.sin(phase)
    
    initial_energy = compute_energy(fields, grid)
    print(f"Initial energy: {initial_energy:.6e}")
    
    # Run simulation
    energies = [initial_energy]
    for step in range(50):
        step_2d_tmz(fields, materials, grid)
        
        energy = compute_energy(fields, grid)
        energies.append(energy)
        
        if step % 10 == 0:
            max_hz = np.max(np.abs(fields.Hz[:, :, 0]))
            max_ex = np.max(np.abs(fields.Ex[:, :, 0]))
            max_ey = np.max(np.abs(fields.Ey[:, :, 0]))
            print(f"Step {step:2d}: Energy={energy:.6e}, Hz_max={max_hz:.6e}, Ex_max={max_ex:.6e}, Ey_max={max_ey:.6e}")
    
    final_energy = energies[-1]
    energy_ratio = final_energy / initial_energy
    print(f"Energy conservation: {energy_ratio:.6f} (should be ≈ 1.0)")
    
    return energies

def compute_energy(fields, grid):
    """Compute electromagnetic energy."""
    Ex = fields.Ex[:, :, 0]
    Ey = fields.Ey[:, :, 0] 
    Hz = fields.Hz[:, :, 0]
    
    eps0 = 8.854e-12
    mu0 = 4*np.pi*1e-7
    
    # Energy density: ½(ε₀E² + μ₀H²)
    e_energy = 0.5 * eps0 * (Ex**2 + Ey**2)
    h_energy = 0.5 * mu0 * Hz**2
    
    # Integrate over volume
    total_energy = np.sum(e_energy + h_energy) * grid.dx * grid.dy
    return total_energy

if __name__ == "__main__":
    test_plane_wave()