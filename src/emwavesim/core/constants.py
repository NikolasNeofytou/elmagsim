"""
Physical constants for electromagnetic simulations.
All values in SI units.
"""

import numpy as np

# Speed of light in vacuum (m/s)
C0 = 299792458.0

# Permeability of free space (H/m)
MU0 = 4 * np.pi * 1e-7

# Permittivity of free space (F/m)
EPS0 = 1.0 / (MU0 * C0 * C0)

# Impedance of free space (Ohms)
Z0 = np.sqrt(MU0 / EPS0)

# Common material properties (relative permittivity)
MATERIAL_EPS_R = {
    "vacuum": 1.0,
    "air": 1.0006,
    "glass": 2.25,  # ~1.5^2
    "water": 80.0,
    "silicon": 11.9,
}

# Typical CFL safety factor for stability
CFL_SAFETY = 0.9
