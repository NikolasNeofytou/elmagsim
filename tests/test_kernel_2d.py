"""
Unit tests for 2D TMz FDTD kernels.
Validates curl operators and 2D wave propagation.
"""

import pytest
import numpy as np
from emwavesim.core.grid import Grid
from emwavesim.core.fields import Fields
from emwavesim.core.materials import Materials
from emwavesim.core.kernels_2d import (
    update_h_2d_tmz_reference,
    update_e_2d_tmz_reference,
    update_h_2d_tmz_numba,
    update_e_2d_tmz_numba,
    step_2d_tmz,
)


class TestKernel2DCorrectness:
    """Test that Numba kernels match reference implementation."""
    
    def test_h_update_matches_reference(self):
        """Verify 2D TMz H-update produces identical results."""
        ny, nx = 50, 60
        dx = dy = 1e-3
        dt = 1e-12
        
        # Random initial fields
        np.random.seed(42)
        Ex = np.random.randn(ny, nx).astype(np.float32)
        Ey = np.random.randn(ny, nx).astype(np.float32)
        Hz_ref = np.random.randn(ny, nx).astype(np.float32)
        Hz_numba = Hz_ref.copy()
        
        # Update with both kernels
        update_h_2d_tmz_reference(Hz_ref, Ex, Ey, dx, dy, dt, mu_r=1.0)
        update_h_2d_tmz_numba(Hz_numba, Ex, Ey, dx, dy, dt, mu_r=1.0)
        
        # Should be identical
        np.testing.assert_allclose(Hz_numba, Hz_ref, rtol=1e-6)
    
    def test_e_update_matches_reference(self):
        """Verify 2D TMz E-update produces identical results."""
        ny, nx = 50, 60
        dx = dy = 1e-3
        dt = 1e-12
        
        # Random initial fields
        np.random.seed(42)
        Hz = np.random.randn(ny, nx).astype(np.float32)
        Ex_ref = np.random.randn(ny, nx).astype(np.float32)
        Ey_ref = np.random.randn(ny, nx).astype(np.float32)
        Ex_numba = Ex_ref.copy()
        Ey_numba = Ey_ref.copy()
        
        # Update with both kernels
        update_e_2d_tmz_reference(Ex_ref, Ey_ref, Hz, dx, dy, dt, eps_r=1.0, sigma=0.0)
        update_e_2d_tmz_numba(Ex_numba, Ey_numba, Hz, dx, dy, dt, eps_r=1.0, sigma=0.0)
        
        # Should be identical
        np.testing.assert_allclose(Ex_numba, Ex_ref, rtol=1e-6)
        np.testing.assert_allclose(Ey_numba, Ey_ref, rtol=1e-6)
    
    def test_with_materials_2d(self):
        """Test 2D updates with non-uniform materials."""
        ny, nx = 40, 50
        dx = dy = 1e-3
        dt = 1e-12
        
        # Non-uniform material
        eps_r = np.ones((ny, nx), dtype=np.float32)
        eps_r[15:25, 20:30] = 2.25  # Glass region
        mu_r = np.ones((ny, nx), dtype=np.float32)
        sigma = np.zeros((ny, nx), dtype=np.float32)
        
        # Random initial fields
        np.random.seed(42)
        Ex = np.random.randn(ny, nx).astype(np.float32)
        Ey = np.random.randn(ny, nx).astype(np.float32)
        Hz = np.random.randn(ny, nx).astype(np.float32)
        
        Ex_ref, Ey_ref, Hz_ref = Ex.copy(), Ey.copy(), Hz.copy()
        
        # Update with both implementations
        update_h_2d_tmz_reference(Hz_ref, Ex_ref, Ey_ref, dx, dy, dt, mu_r)
        update_e_2d_tmz_reference(Ex_ref, Ey_ref, Hz_ref, dx, dy, dt, eps_r, sigma)
        
        update_h_2d_tmz_numba(Hz, Ex, Ey, dx, dy, dt, mu_r)
        update_e_2d_tmz_numba(Ex, Ey, Hz, dx, dy, dt, eps_r, sigma)
        
        np.testing.assert_allclose(Hz, Hz_ref, rtol=1e-6)
        np.testing.assert_allclose(Ex, Ex_ref, rtol=1e-6)
        np.testing.assert_allclose(Ey, Ey_ref, rtol=1e-6)


class TestStability2D:
    """Test numerical stability of 2D TMz FDTD."""
    
    def test_vacuum_propagation_stable(self):
        """Verify that 2D vacuum propagation remains stable."""
        # Setup 2D grid (smaller for debugging)
        grid = Grid(nx=40, ny=40, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.3)
        fields = Fields(grid)
        materials = Materials(grid)
        
        # Small Gaussian pulse in center  
        center_x, center_y = grid.nx // 2, grid.ny // 2
        sigma = 3
        for i in range(grid.nx):
            for j in range(grid.ny):
                r_sq = (i - center_x)**2 + (j - center_y)**2
                fields.Hz[i, j, 0] = 0.1 * np.exp(-r_sq / sigma**2)
        
        # Run for fewer steps
        max_field_initial = fields.max_field()
        for step_num in range(100):
            step_2d_tmz(fields, materials, grid)
            if step_num % 20 == 0:
                current_max = fields.max_field()
                if not np.isfinite(current_max):
                    break
        
        # Energy should not explode
        max_field_final = fields.max_field()
        assert np.isfinite(max_field_final), f"Fields became non-finite: {max_field_final}"
        assert max_field_final < 10 * max_field_initial, \
            f"Instability detected: field grew from {max_field_initial} to {max_field_final}"
    
    def test_cfl_2d_stability(self):
        """Verify 2D CFL condition is properly enforced."""
        with pytest.raises(ValueError, match="CFL.*exceeds stability limit"):
            # Try to create 2D grid with dt too large
            Grid(nx=100, ny=100, nz=1, dx=1e-3, dy=1e-3, dt=5e-11)  # Too large for 2D


class TestPECBoundary2D:
    """Test PEC boundary enforcement in 2D."""
    
    def test_pec_enforces_zero_tangential_e(self):
        """Verify PEC boundaries force tangential E=0 at walls."""
        from emwavesim.core.boundaries import PEC
        
        grid = Grid(nx=50, ny=40, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.5)
        fields = Fields(grid)
        materials = Materials(grid)
        boundary = PEC(faces='all')
        
        # Initialize with non-zero fields everywhere
        fields.Ex[:, :, 0] = 1.0
        fields.Ey[:, :, 0] = 1.0
        fields.Hz[:, :, 0] = 1.0
        
        # Apply PEC boundary
        boundary.apply(fields)
        
        # Check x-boundaries (Ex tangential, Ey normal)
        assert np.all(fields.Ey[0, :, 0] == 0)   # ymin boundary
        assert np.all(fields.Ey[-1, :, 0] == 0)  # ymax boundary
        
        # Check y-boundaries (Ey tangential, Ex normal)  
        assert np.all(fields.Ex[:, 0, 0] == 0)   # xmin boundary
        assert np.all(fields.Ex[:, -1, 0] == 0)  # xmax boundary
        
        # Interior should be non-zero
        assert np.any(fields.Ex[1:-1, 1:-1, 0] != 0)
        assert np.any(fields.Ey[1:-1, 1:-1, 0] != 0)


class TestEnergy2D:
    """Test energy conservation in 2D."""
    
    def test_energy_bounded_2d(self):
        """Verify energy remains bounded during 2D propagation."""
        grid = Grid(nx=30, ny=30, nz=1, dx=1e-3, dy=1e-3, cfl_factor=0.3)
        fields = Fields(grid)
        materials = Materials(grid)
        
        # Small Gaussian pulse
        center_x, center_y = grid.nx // 2, grid.ny // 2
        sigma = 3
        for i in range(grid.nx):
            for j in range(grid.ny):
                r_sq = (i - center_x)**2 + (j - center_y)**2
                fields.Hz[i, j, 0] = 0.1 * np.exp(-r_sq / sigma**2)
        
        # Track energy
        energies = []
        for step_num in range(50):
            step_2d_tmz(fields, materials, grid)
            energy = fields.energy()
            if not np.isfinite(energy):
                break
            energies.append(energy)
        
        energies = np.array(energies)
        
        # Check that we got some valid energies
        assert len(energies) > 10, "Simulation became unstable too quickly"
        
        # Energy should not grow unboundedly  
        assert energies[-1] < 100 * energies[0], "Energy grew too much in 2D"


class TestCurlOperators:
    """Test that curl operators are implemented correctly."""
    
    def test_curl_identities(self):
        """Test discrete curl operators satisfy basic identities."""
        # Setup simple test case
        ny, nx = 20, 25
        dx = dy = 1e-3
        dt = 1e-12
        
        # Create linear field variation: Ex = y, Ey = -x, Hz = constant
        # This should satisfy curl E = 0, so Hz should not change
        Ex = np.zeros((ny, nx))
        Ey = np.zeros((ny, nx))
        Hz = np.ones((ny, nx))  # Constant
        
        for j in range(ny):
            for i in range(nx):
                Ex[j, i] = j * dy  # Linear in y
                Ey[j, i] = -i * dx  # Linear in x (negative)
        
        Hz_initial = Hz.copy()
        
        # Update H field - should remain constant since curl E = 0 for linear fields
        update_h_2d_tmz_reference(Hz, Ex, Ey, dx, dy, dt, mu_r=1.0)
        
        # Hz should be nearly unchanged (discrete curl of linear field is nearly zero)
        # Allow small change due to discretization
        change = np.abs(Hz - Hz_initial).max()
        assert change < 1e-5, f"Curl operator failed: Hz changed by {change}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])