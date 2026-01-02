#!/usr/bin/env python3
"""
Test minimal 2D FDTD with proper separation of update steps.
"""

import numpy as np
from emwavesim.core.constants import MU0, EPS0, C0

def test_minimal_2d():
    """Test minimal 2D FDTD implementation."""
    
    # Tiny grid
    nx, ny = 10, 10
    dx = dy = 1e-3
    dt = 0.5 * dx / (C0 * np.sqrt(2))  # Conservative CFL
    
    print(f"dx={dx}, dy={dy}, dt={dt}")
    print(f"CFL = c*dt*sqrt(1/dx² + 1/dy²) = {C0*dt*np.sqrt(1/dx**2 + 1/dy**2):.3f} (should be < 1)")
    
    # Field arrays
    Hz = np.zeros((nx, ny))
    Ex = np.zeros((nx, ny)) 
    Ey = np.zeros((nx, ny))
    
    # Initialize with single point
    Hz[nx//2, ny//2] = 0.01
    
    print(f"Initial: Hz_max={np.max(np.abs(Hz))}, Ex_max={np.max(np.abs(Ex))}, Ey_max={np.max(np.abs(Ey))}")
    
    # Simulate
    for step in range(20):
        # Store old values for update
        Hz_old = Hz.copy()
        Ex_old = Ex.copy()
        Ey_old = Ey.copy()
        
        # Update H using old E values
        for i in range(nx-1):
            for j in range(ny-1):
                curl_e = (Ey_old[i+1, j] - Ey_old[i, j]) / dx - (Ex_old[i, j+1] - Ex_old[i, j]) / dy
                Hz[i, j] -= (dt / MU0) * curl_e
        
        # Update E using new H values  
        for i in range(nx):
            for j in range(1, ny):
                curl_h = (Hz[i, j] - Hz[i, j-1]) / dy
                Ex[i, j] += (dt / EPS0) * curl_h
        
        for i in range(1, nx):
            for j in range(ny):
                curl_h = -(Hz[i, j] - Hz[i-1, j]) / dx
                Ey[i, j] += (dt / EPS0) * curl_h
        
        if step % 5 == 0:
            hz_max = np.max(np.abs(Hz))
            ex_max = np.max(np.abs(Ex))
            ey_max = np.max(np.abs(Ey))
            energy = 0.5 * EPS0 * np.sum(Ex**2 + Ey**2) + 0.5 * MU0 * np.sum(Hz**2)
            print(f"Step {step:2d}: Hz={hz_max:.6f}, Ex={ex_max:.6f}, Ey={ey_max:.6f}, Energy={energy:.6e}")
            
            if hz_max > 100 or ex_max > 100 or ey_max > 100:
                print("Fields exploded!")
                break

if __name__ == "__main__":
    test_minimal_2d()