"""
Debug 2D TMz instability by checking Maxwell equations carefully.
"""

import numpy as np
import matplotlib.pyplot as plt

# Let's validate the correct TMz equations:
# For TMz mode (Ez=0, Hx=0, Hy=0), we have Ex, Ey, Hz

# Maxwell's equations:
# ∇ × E = -∂B/∂t = -μ₀ ∂H/∂t
# ∇ × H = ∂D/∂t = ε₀ ∂E/∂t

# In 2D TMz:
# (∇ × E)z = ∂Ey/∂x - ∂Ex/∂y = -μ₀ ∂Hz/∂t
# (∇ × H)x = ∂Hz/∂y = ε₀ ∂Ex/∂t  
# (∇ × H)y = -∂Hz/∂x = ε₀ ∂Ey/∂t

# So the correct update equations are:
# ∂Hz/∂t = -(1/μ₀) * (∂Ey/∂x - ∂Ex/∂y)
# ∂Ex/∂t = (1/ε₀) * ∂Hz/∂y
# ∂Ey/∂t = -(1/ε₀) * ∂Hz/∂x

print("TMz Maxwell equations (correct):")
print("∂Hz/∂t = -(1/μ₀) * (∂Ey/∂x - ∂Ex/∂y)")
print("∂Ex/∂t = (1/ε₀) * ∂Hz/∂y")  
print("∂Ey/∂t = -(1/ε₀) * ∂Hz/∂x")

# Check current implementation
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from emwavesim.core.constants import EPS0, MU0

print(f"\nConstants: μ₀ = {MU0}, ε₀ = {EPS0}")
print(f"Speed of light: c = 1/√(μ₀ε₀) = {1/np.sqrt(MU0*EPS0):.0f} m/s")