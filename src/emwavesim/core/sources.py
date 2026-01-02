"""
Source implementations for FDTD simulations.
Supports hard sources, soft sources, and various waveforms.
"""

import numpy as np


class Source:
    """Base class for field sources."""
    
    def __init__(self, component, position, waveform):
        """
        Args:
            component: Field component ('Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz')
            position: Grid position (i, j, k) or slice for plane sources
            waveform: Waveform object (e.g., Gaussian, Sine)
        """
        self.component = component
        self.position = position
        self.waveform = waveform
    
    def inject(self, fields, time_step, dt, soft=True):
        """
        Inject source into fields at current time step.
        
        Args:
            fields: Fields object
            time_step: Current time step number
            dt: Time step size
            soft: If True, add to existing field (soft source)
                 If False, overwrite field (hard source)
        """
        value = self.waveform(time_step * dt)
        field_array = getattr(fields, self.component)
        
        if soft:
            field_array[self.position] += value
        else:
            field_array[self.position] = value


class GaussianWaveform:
    """
    Gaussian pulse waveform.
    
    f(t) = amplitude * exp(-((t - t0) / tau)^2)
    """
    
    def __init__(self, amplitude=1.0, t0=None, tau=1e-11, freq=None):
        """
        Args:
            amplitude: Peak amplitude
            t0: Center time (default 3*tau)
            tau: Pulse width (default 10 ps)
            freq: Optional modulation frequency (creates Gaussian-modulated sine)
        """
        self.amplitude = amplitude
        self.tau = tau
        self.t0 = t0 if t0 is not None else 3 * tau
        self.freq = freq
    
    def __call__(self, t):
        """Evaluate waveform at time t."""
        envelope = self.amplitude * np.exp(-((t - self.t0) / self.tau)**2)
        if self.freq is not None:
            return envelope * np.sin(2 * np.pi * self.freq * t)
        return envelope


class SineWaveform:
    """
    Continuous sine wave with optional ramp-up.
    
    f(t) = amplitude * sin(2*pi*freq*t) * ramp(t)
    """
    
    def __init__(self, amplitude=1.0, freq=1e9, phase=0.0, ramp_time=None):
        """
        Args:
            amplitude: Peak amplitude
            freq: Frequency in Hz
            phase: Phase offset in radians
            ramp_time: Time to ramp from 0 to full amplitude (None = no ramp)
        """
        self.amplitude = amplitude
        self.freq = freq
        self.phase = phase
        self.ramp_time = ramp_time
    
    def __call__(self, t):
        """Evaluate waveform at time t."""
        value = self.amplitude * np.sin(2 * np.pi * self.freq * t + self.phase)
        
        if self.ramp_time is not None and t < self.ramp_time:
            # Linear ramp-up
            value *= t / self.ramp_time
            
        return value


class PlaneWaveSource:
    """
    Plane wave source propagating in a specified direction.
    Uses Total-Field/Scattered-Field formulation for cleaner boundaries.
    """
    
    def __init__(self, waveform, direction='x', polarization='y', 
                 tf_sf_boundary=10):
        """
        Args:
            waveform: Waveform object
            direction: Propagation direction ('x', 'y', or 'z')
            polarization: E-field polarization direction
            tf_sf_boundary: Grid cells from edge for TF/SF interface
        """
        self.waveform = waveform
        self.direction = direction
        self.polarization = polarization
        self.tf_sf_boundary = tf_sf_boundary
    
    def inject(self, fields, time_step, dt, soft=True):
        """Inject plane wave using TF/SF formulation."""
        # This is a placeholder - full TF/SF implementation comes later
        # For now, just inject at boundary plane
        from .constants import C0, Z0
        
        t = time_step * dt
        value = self.waveform(t)
        
        # Inject E and H fields at appropriate boundary
        # Simplified version - full implementation in kernels
        if self.direction == 'x':
            idx = self.tf_sf_boundary
            if self.polarization == 'y':
                fields.Ey[idx, :, :] = value if not soft else fields.Ey[idx, :, :] + value
                fields.Hz[idx, :, :] = value / Z0 if not soft else fields.Hz[idx, :, :] + value / Z0
