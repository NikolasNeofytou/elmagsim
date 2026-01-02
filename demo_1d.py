"""
Demo: 1D Gaussian pulse propagation with Fresnel reflection.
Shows our FDTD simulator in action with real-time visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from emwavesim.core.grid import Grid
from emwavesim.core.materials import Materials
from emwavesim.core.sources import Source, GaussianWaveform
from emwavesim.core.boundaries import PEC
from emwavesim.sim.simulation import Simulation, Probe


class FDTD1DDemo:
    """Interactive 1D FDTD demonstration."""
    
    def __init__(self):
        """Setup the simulation scenario."""
        # Create 1D grid (200 cells, 1mm spacing)
        self.grid = Grid(nx=200, ny=1, nz=1, dx=1e-3, cfl_factor=0.9)
        print(f"Grid: {self.grid}")
        
        # Materials: air-glass interface
        materials = Materials(self.grid)
        interface_idx = 120  # Interface at x = 120mm
        materials.add_box(interface_idx, 200, eps_r=2.25)  # Glass (n=1.5)
        
        # Simulation setup
        self.sim = Simulation(self.grid, materials)
        
        # Add PEC boundaries at ends
        self.sim.add_boundary(PEC(['xmin', 'xmax']))
        
        # Gaussian pulse source
        source_idx = 40
        waveform = GaussianWaveform(amplitude=1.0, tau=20*self.grid.dt, freq=1e10)
        source = Source('Ey', (source_idx, 0, 0), waveform)
        self.sim.add_source(source)
        
        # Add probes
        self.sim.add_probe(Probe((source_idx + 30, 0, 0), 'Ey', 'incident'))
        self.sim.add_probe(Probe((interface_idx - 10, 0, 0), 'Ey', 'before_interface'))
        self.sim.add_probe(Probe((interface_idx + 10, 0, 0), 'Ey', 'transmitted'))
        
        # Store interface location for visualization
        self.interface_idx = interface_idx
        
        # Animation setup
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(12, 8))
        self.setup_plots()
    
    def setup_plots(self):
        """Initialize the plot elements."""
        # Spatial coordinates
        self.x = np.arange(self.grid.nx) * self.grid.dx * 1000  # mm
        
        # Top plot: Field distribution
        self.ax1.set_xlim(0, self.x[-1])
        self.ax1.set_ylim(-1.5, 1.5)
        self.ax1.set_xlabel('Position (mm)')
        self.ax1.set_ylabel('Electric Field Ey (V/m)')
        self.ax1.set_title('1D FDTD: Gaussian Pulse Reflection at Air-Glass Interface')\n        self.ax1.grid(True, alpha=0.3)
        \n        # Mark interface
        interface_x = self.interface_idx * self.grid.dx * 1000
        self.ax1.axvline(interface_x, color='red', linestyle='--', alpha=0.7, label='Air-Glass Interface')
        self.ax1.legend()
        \n        # Field line
        self.field_line, = self.ax1.plot([], [], 'b-', linewidth=2, label='Ey field')
        \n        # Bottom plot: Probe traces
        self.ax2.set_xlabel('Time (ps)')
        self.ax2.set_ylabel('Electric Field (V/m)')
        self.ax2.set_title('Probe Time Traces')
        self.ax2.grid(True, alpha=0.3)
        \n        self.probe_lines = {}
        colors = ['blue', 'green', 'orange']
        for i, probe in enumerate(self.sim.probes):
            line, = self.ax2.plot([], [], color=colors[i], label=probe.name)
            self.probe_lines[probe.name] = line
        self.ax2.legend()
        \n        # Info text
        self.info_text = self.ax1.text(0.02, 0.95, '', transform=self.ax1.transAxes, 
                                      verticalalignment='top', fontfamily='monospace')
    
    def update_frame(self, frame):
        """Update animation frame."""
        # Run simulation steps
        steps_per_frame = 5
        self.sim.step(steps_per_frame)
        
        # Get current field distribution
        ey_field = self.sim.get_1d_data('Ey')
        self.field_line.set_data(self.x, ey_field)
        
        # Update probe traces
        max_time_ps = 0
        for probe in self.sim.probes:
            times, values = probe.get_data()
            if len(times) > 0:
                times_ps = times * 1e12  # Convert to picoseconds
                max_time_ps = max(max_time_ps, times_ps[-1])
                self.probe_lines[probe.name].set_data(times_ps, values)
        
        # Adjust time axis
        if max_time_ps > 0:
            self.ax2.set_xlim(0, max(50, max_time_ps * 1.1))
            
        # Auto-scale probe amplitude
        all_probe_values = []
        for probe in self.sim.probes:
            _, values = probe.get_data()
            if len(values) > 0:
                all_probe_values.extend(values)
        
        if all_probe_values:
            max_val = max(np.abs(all_probe_values))
            self.ax2.set_ylim(-max_val * 1.1, max_val * 1.1)
        
        # Update info text
        energy = self.sim.get_energy()
        info = f'Step: {self.sim.time_step}\\nTime: {self.sim.time*1e12:.1f} ps\\nCFL: {self.grid.cfl:.3f}\\nEnergy: {energy:.2e} J'
        self.info_text.set_text(info)
        
        return [self.field_line] + list(self.probe_lines.values()) + [self.info_text]
    
    def run_demo(self):
        """Run the interactive demo."""
        print("Starting 1D FDTD Demo...")
        print("Watch the Gaussian pulse propagate and reflect at the air-glass interface")
        print("Theoretical reflection coefficient:", self.calculate_reflection_coefficient())
        
        # Create animation
        anim = FuncAnimation(self.fig, self.update_frame, frames=1000,
                           interval=50, blit=False, repeat=True)
        
        plt.tight_layout()
        plt.show()
        
        # Print final analysis
        self.analyze_results()
    
    def calculate_reflection_coefficient(self):
        """Calculate theoretical Fresnel reflection coefficient."""
        n1 = 1.0  # Air
        n2 = np.sqrt(2.25)  # Glass (eps_r = 2.25)
        r = (n1 - n2) / (n1 + n2)
        return r**2
    
    def analyze_results(self):
        """Analyze simulation results."""
        print("\\nSimulation completed!")
        print(f"Total time steps: {self.sim.time_step}")
        print(f"Final simulation time: {self.sim.time*1e12:.1f} ps")
        print(f"Final energy: {self.sim.get_energy():.2e} J")
        
        # Analyze probe data
        for probe in self.sim.probes:
            times, values = probe.get_data()
            if len(values) > 0:
                print(f"Probe '{probe.name}': max amplitude = {np.abs(values).max():.3f} V/m")


def main():
    """Run the 1D FDTD demonstration."""
    demo = FDTD1DDemo()
    demo.run_demo()


if __name__ == "__main__":
    main()