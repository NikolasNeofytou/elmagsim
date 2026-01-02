"""
Simple command-line demo showing FDTD simulation output.
Runs without GUI for quick verification.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from emwavesim.core.grid import Grid
from emwavesim.core.materials import Materials
from emwavesim.core.sources import Source, GaussianWaveform
from emwavesim.sim.simulation import Simulation, Probe


def demo_1d_reflection():
    """Demonstrate 1D Fresnel reflection."""
    print("=== 1D FDTD Demo: Fresnel Reflection ===")
    
    # Setup simulation
    grid = Grid(nx=200, ny=1, nz=1, dx=1e-3, cfl_factor=0.9)
    materials = Materials(grid)
    
    # Air-glass interface at x=120
    interface_idx = 120
    materials.add_box(interface_idx, 200, eps_r=2.25)  # Glass
    
    sim = Simulation(grid, materials)
    
    # Add Gaussian pulse source
    source_idx = 40
    waveform = GaussianWaveform(amplitude=1.0, tau=20*grid.dt)
    source = Source('Ey', (source_idx, 0, 0), waveform)
    sim.add_source(source)
    
    # Add probes
    probe_incident = Probe((source_idx + 20, 0, 0), 'Ey', 'incident')
    probe_transmitted = Probe((interface_idx + 20, 0, 0), 'Ey', 'transmitted')
    sim.add_probe(probe_incident)
    sim.add_probe(probe_transmitted)
    
    print(f"Grid: {grid}")
    print(f"Interface at x = {interface_idx * grid.dx * 1000:.1f} mm")
    
    # Run simulation
    total_steps = 2000
    energies = []
    
    print(f"Running {total_steps} time steps...")
    for step in range(total_steps):
        sim.step(1)
        if step % 400 == 0:
            energy = sim.get_energy()
            energies.append(energy)
            max_field = sim.fields.max_field()
            print(f"  Step {step:4d}: energy={energy:.2e} J, max_field={max_field:.3f} V/m")
    
    # Analyze results
    print("\\n=== Results ===")
    
    # Get probe data
    times_i, values_i = probe_incident.get_data()
    times_t, values_t = probe_transmitted.get_data()
    
    print(f"Incident probe: {len(values_i)} samples, max = {np.abs(values_i).max():.3f} V/m")
    print(f"Transmitted probe: {len(values_t)} samples, max = {np.abs(values_t).max():.3f} V/m")
    
    # Calculate transmission coefficient
    if len(values_i) > 0 and len(values_t) > 0:
        max_incident = np.abs(values_i).max()
        max_transmitted = np.abs(values_t).max()
        if max_incident > 0:
            measured_transmission = max_transmitted / max_incident
            
            # Theoretical values
            n1, n2 = 1.0, np.sqrt(2.25)  # air, glass
            r_theory = ((n1 - n2) / (n1 + n2))**2
            t_theory = 1 - r_theory
            t_amplitude_theory = np.sqrt(t_theory)
            
            print(f"\\nMeasured transmission coefficient: {measured_transmission:.3f}")
            print(f"Theoretical transmission coefficient: {t_amplitude_theory:.3f}")
            print(f"Relative error: {abs(measured_transmission - t_amplitude_theory)/t_amplitude_theory*100:.1f}%")
    
    # Plot final field distribution
    x_mm = np.arange(grid.nx) * grid.dx * 1000
    ey_field = sim.get_1d_data('Ey')
    
    plt.figure(figsize=(10, 6))
    plt.subplot(2, 1, 1)
    plt.plot(x_mm, ey_field, 'b-', linewidth=2)
    plt.axvline(interface_idx * grid.dx * 1000, color='r', linestyle='--', alpha=0.7, label='Interface')
    plt.xlabel('Position (mm)')
    plt.ylabel('Ey (V/m)')
    plt.title('Final Field Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot probe traces
    plt.subplot(2, 1, 2)
    if len(times_i) > 0:
        plt.plot(times_i * 1e12, values_i, 'b-', label='Incident')
    if len(times_t) > 0:
        plt.plot(times_t * 1e12, values_t, 'r-', label='Transmitted')
    plt.xlabel('Time (ps)')
    plt.ylabel('Ey (V/m)')
    plt.title('Probe Time Traces')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\\nDemo completed! The plots show the field distribution and probe traces.")
    print("You can see the Gaussian pulse propagating and the reflected/transmitted waves.")


def demo_simple_propagation():
    """Simple wave propagation demo without reflection."""
    print("\\n=== Simple 1D Wave Propagation ===")
    
    # Small grid for quick demo
    grid = Grid(nx=100, ny=1, nz=1, dx=1e-3, cfl_factor=0.9)
    materials = Materials(grid)  # Vacuum
    sim = Simulation(grid, materials)
    
    # Gaussian pulse in center
    center = 50
    for i in range(grid.nx):
        r = abs(i - center)
        sim.fields.Ey[i, 0, 0] = np.exp(-(r/5)**2)
    
    print(f"Initial max field: {sim.fields.max_field():.3f} V/m")
    print(f"Initial energy: {sim.get_energy():.2e} J")
    
    # Propagate for several steps
    for step in [0, 50, 100, 150]:
        if step > 0:
            sim.step(50)
        
        max_field = sim.fields.max_field()
        energy = sim.get_energy()
        print(f"Step {step:3d}: max_field={max_field:.3f} V/m, energy={energy:.2e} J")
    
    print("\\nSimple propagation demo completed!")


if __name__ == "__main__":
    # Run both demos
    demo_simple_propagation()
    demo_1d_reflection()