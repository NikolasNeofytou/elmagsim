"""
Unit tests for 1D FDTD kernels.
Validates numerical correctness and stability.
"""

import pytest
import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_1d import (
    update_h_1d_reference,
    update_e_1d_reference,
    update_h_1d_numba,
    update_e_1d_numba,
    step_1d,
)


class TestKernel1DCorrectness:
    """Test that Numba kernels match reference implementation."""
    
    def test_h_update_matches_reference(self):
        """Verify Numba H-update produces identical results to reference."""
        nx = 100
        dx = 1e-3
        dt = 1e-12
        
        # Random initial fields
        np.random.seed(42)
        Ey = np.random.randn(nx).astype(np.float32)
        Hz_ref = np.random.randn(nx).astype(np.float32)
        Hz_numba = Hz_ref.copy()
        
        # Update with both kernels
        update_h_1d_reference(Hz_ref, Ey, dx, dt, mu_r=1.0)
        update_h_1d_numba(Hz_numba, Ey, dx, dt, mu_r=1.0)
        
        # Should be identical
        np.testing.assert_allclose(Hz_numba, Hz_ref, rtol=1e-6)
    
    def test_e_update_matches_reference(self):
        """Verify Numba E-update produces identical results to reference."""
        nx = 100
        dx = 1e-3
        dt = 1e-12
        
        # Random initial fields
        np.random.seed(42)
        Hz = np.random.randn(nx).astype(np.float32)
        Ey_ref = np.random.randn(nx).astype(np.float32)
        Ey_numba = Ey_ref.copy()
        
        # Update with both kernels
        update_e_1d_reference(Ey_ref, Hz, dx, dt, eps_r=1.0, sigma=0.0)
        update_e_1d_numba(Ey_numba, Hz, dx, dt, eps_r=1.0, sigma=0.0)
        
        # Should be identical
        np.testing.assert_allclose(Ey_numba, Ey_ref, rtol=1e-6)
    
    def test_with_materials(self):
        """Test updates with non-vacuum materials."""
        nx = 100
        dx = 1e-3
        dt = 1e-12
        
        # Non-uniform material
        eps_r = np.ones(nx, dtype=np.float32)
        eps_r[40:60] = 2.25  # Glass region
        mu_r = np.ones(nx, dtype=np.float32)
        sigma = np.zeros(nx, dtype=np.float32)
        
        # Random initial fields
        np.random.seed(42)
        Ey = np.random.randn(nx).astype(np.float32)
        Hz = np.random.randn(nx).astype(np.float32)
        
        Ey_ref = Ey.copy()
        Hz_ref = Hz.copy()
        
        # Update with both implementations
        update_h_1d_reference(Hz_ref, Ey_ref, dx, dt, mu_r)
        update_e_1d_reference(Ey_ref, Hz_ref, dx, dt, eps_r, sigma)
        
        update_h_1d_numba(Hz, Ey, dx, dt, mu_r)
        update_e_1d_numba(Ey, Hz, dx, dt, eps_r, sigma)
        
        np.testing.assert_allclose(Hz, Hz_ref, rtol=1e-6)
        np.testing.assert_allclose(Ey, Ey_ref, rtol=1e-6)


class TestStability1D:
    """Test numerical stability of 1D FDTD."""
    
    def test_vacuum_propagation_stable(self):
        """Verify that vacuum propagation remains stable."""
        # Setup 1D grid
        grid = Grid(nx=200, ny=1, nz=1, dx=1e-3)
        fields = Fields(grid)
        materials = Materials(grid)
        
        # Gaussian pulse in center
        center = grid.nx // 2
        sigma = 5
        for i in range(grid.nx):
            fields.Ey[i, 0, 0] = np.exp(-((i - center) / sigma)**2)
        
        # Run for many steps
        max_field_initial = fields.max_field()
        for _ in range(1000):
            step_1d(fields, materials, grid)
        
        # Energy should not explode (allow some growth from boundaries)
        max_field_final = fields.max_field()
        assert max_field_final < 10 * max_field_initial, \
            f"Instability detected: field grew from {max_field_initial} to {max_field_final}"
    
    def test_cfl_violation_raises(self):
        """Verify that CFL violation is caught."""
        with pytest.raises(ValueError, match="CFL.*exceeds stability limit"):
            # Try to create grid with dt too large
            Grid(nx=100, dx=1e-3, dt=1e-10)  # Way too large for stability


class TestPECBoundary1D:
    """Test PEC boundary enforcement in 1D."""
    
    def test_pec_enforces_zero_e(self):
        """Verify PEC boundaries force E=0 at walls."""
        from emwavesim.core.boundaries import PEC
        
        grid = Grid(nx=100, ny=1, nz=1, dx=1e-3)
        fields = Fields(grid)
        materials = Materials(grid)
        boundary = PEC(faces='all')
        
        # Initialize with non-zero fields everywhere
        fields.Ey[:, 0, 0] = 1.0
        
        # Apply PEC boundary
        boundary.apply(fields)
        
        # Boundaries should be zero
        assert fields.Ey[0, 0, 0] == 0.0
        assert fields.Ey[-1, 0, 0] == 0.0
        
        # Interior should be non-zero
        assert np.any(fields.Ey[1:-1, 0, 0] != 0)


class TestEnergy1D:
    """Test energy conservation in 1D."""
    
    def test_energy_bounded(self):
        """Verify energy remains bounded during propagation."""
        grid = Grid(nx=200, ny=1, nz=1, dx=1e-3)
        fields = Fields(grid)
        materials = Materials(grid)
        
        # Gaussian pulse
        center = grid.nx // 2
        sigma = 5
        for i in range(grid.nx):
            fields.Ey[i, 0, 0] = np.exp(-((i - center) / sigma)**2)
        
        # Track energy
        energies = []
        for _ in range(500):
            step_1d(fields, materials, grid)
            energies.append(fields.energy())
        
        energies = np.array(energies)
        
        # Energy should not grow unboundedly
        # (Some growth expected due to boundary reflections)
        assert energies[-1] < 5 * energies[0], "Energy grew too much"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
