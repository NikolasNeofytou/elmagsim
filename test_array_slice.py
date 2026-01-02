#!/usr/bin/env python3
"""Test if array slicing is causing issues in the 2D kernels."""

import sys
sys.path.append('src')

import numpy as np
from emwavesim.core.constants import MU0, EPS0, C0

def test_array_slicing():
    # Test with 3D arrays (like Fields class) - use same grid as debug
    nx, ny, nz = 10, 10, 1
    dx = dy = 1e-3
    dt = 0.5 * dx / (C0 * np.sqrt(2)) * 0.1 / 0.5  # Same as CFL=0.1
    
    # Create 3D field arrays 
    Hz_3d = np.zeros((nx, ny, nz))
    Ex_3d = np.zeros((nx, ny, nz))
    Ey_3d = np.zeros((nx, ny, nz))
    
    # Initialize center cell in 2D slice - same as debug
    Hz_3d[5, 5, 0] = 0.01
    
    print("3D array test:")
    print(f"Initial Hz_3d[:,:,0] max: {np.max(Hz_3d[:,:,0])}")
    
    # Simulate the kernel calling pattern
    Hz_2d = Hz_3d[:, :, 0]  # This is a view, not a copy!
    Ex_2d = Ex_3d[:, :, 0]
    Ey_2d = Ey_3d[:, :, 0]
    
    print(f"2D slice Hz max: {np.max(Hz_2d)}")
    
    # Call our kernel update function 
    from emwavesim.core.kernels_2d import update_h_2d_tmz_reference, update_e_2d_tmz_reference
    
    for step in range(3):
        # Update H using current E
        update_h_2d_tmz_reference(Hz_2d, Ex_2d, Ey_2d, dx, dy, dt, 1.0)
        
        # Update E using updated H
        update_e_2d_tmz_reference(Ex_2d, Ey_2d, Hz_2d, dx, dy, dt, 1.0, 0.0)
        
        max_hz = np.max(np.abs(Hz_2d))
        max_ex = np.max(np.abs(Ex_2d))
        max_ey = np.max(np.abs(Ey_2d))
        
        print(f"Step {step}: Hz={max_hz:.6f}, Ex={max_ex:.6f}, Ey={max_ey:.6f}")
    
    # Now test with true 2D arrays (like minimal test) - same params
    print("\n2D array test:")
    Hz_2d_true = np.zeros((nx, ny))
    Ex_2d_true = np.zeros((nx, ny))
    Ey_2d_true = np.zeros((nx, ny))
    
    Hz_2d_true[5, 5] = 0.01
    
    print(f"Initial Hz_2d_true max: {np.max(Hz_2d_true)}")
    
    for step in range(3):
        update_h_2d_tmz_reference(Hz_2d_true, Ex_2d_true, Ey_2d_true, dx, dy, dt, 1.0)
        update_e_2d_tmz_reference(Ex_2d_true, Ey_2d_true, Hz_2d_true, dx, dy, dt, 1.0, 0.0)
        
        max_hz = np.max(np.abs(Hz_2d_true))
        max_ex = np.max(np.abs(Ex_2d_true))
        max_ey = np.max(np.abs(Ey_2d_true))
        
        print(f"Step {step}: Hz={max_hz:.6f}, Ex={max_ex:.6f}, Ey={max_ey:.6f}")

if __name__ == "__main__":
    test_array_slicing()