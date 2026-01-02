# ElMagSim Design Documentation

## Overview

ElMagSim is a 3D university-level educational electromagnetic waves simulator built on the **Finite Difference Time Domain (FDTD)** method using the **Yee scheme**. This document explains our architectural decisions, technology choices, and design rationale.

## Why FDTD with Yee Scheme?

**FDTD is ideal for educational visualization** because:
- **Time-domain**: Shows wave propagation in real-time
- **Natural visualization**: Students see fields evolving step-by-step
- **Canonical problems**: Maps perfectly to textbook EM topics (polarization, reflection, cavities, waveguides, radiation)
- **Stability**: Well-understood CFL stability condition teaches numerical limits

**Yee scheme advantages**:
- Second-order accurate in space and time
- Natural enforcement of Gauss's laws
- Staggered grid inherently stable for Maxwell's equations
- Standard in computational electromagnetics

## Four-Layer Architecture

### 1. Numerics Core (`core/`)
**Purpose**: Owns field arrays and update kernels
**Files**: `grid.py`, `fields.py`, `materials.py`, `kernels_*.py`

**Why this layer?**
- **Separation of concerns**: Physics algorithms isolated from scenarios
- **Performance**: Inner loops can be optimized (Numba/Taichi) without affecting rest
- **Testability**: Numerical kernels validated independently
- **Educational clarity**: Core equations visible and clean

### 2. Scenario Layer (`sim/`)
**Purpose**: Creates geometry, materials, sources for specific problems
**Files**: `simulation.py`, `scenes/`

**Why this layer?**
- **Problem setup**: Encapsulates "what to simulate" vs "how to simulate"
- **Reusability**: Different scenarios use same numerical core
- **Pedagogical**: Each scene teaches specific EM concept

### 3. Instrumentation Layer (`sim/probes.py`)
**Purpose**: Measurement and analysis (probes, slices, spectra, energy)
**Files**: `probes.py`

**Why separate layer?**
- **University-grade**: Transforms raw simulation into analyzable data
- **Scientific workflow**: FFT, energy conservation, probe traces
- **Quantitative validation**: Compare against theory (Fresnel, resonances)

### 4. Visualization/UI Layer (`viz/`, `app/`)
**Purpose**: Rendering and interactive controls
**Files**: `renderer_pyvista.py`, `main.py`

**Why this layer?**
- **Technology flexibility**: Can swap renderers (VTK→WebGL→matplotlib)
- **Performance isolation**: Visualization doesn't affect physics
- **User experience**: Interactive controls separate from simulation logic

## Technology Stack Choices

### Python + NumPy
**Why**: 
- **Development speed**: Rapid prototyping and iteration
- **Educational**: Readable code for students to study
- **Ecosystem**: Rich scientific computing libraries
- **Debugging**: Easy to inspect field arrays and intermediate results

**Trade-offs**: Slower than C++/CUDA but acceptable for educational grid sizes (80³-120³)

### Numba for Performance-Critical Kernels
**Why**:
- **Selective optimization**: Only inner time-stepping loops need speed
- **Python compatibility**: No separate C++ build complexity
- **JIT compilation**: Near-C performance where needed
- **Future migration path**: Can replace with Taichi later

**Current status**: Placeholder implementations (removed JIT decorators during testing phase)

### PyVista/VTK for Visualization
**Why**:
- **Scientific visualization**: Built for 3D field data
- **Rich rendering**: Isosurfaces, slices, vector fields
- **Interactive**: Built-in camera controls, picking
- **Cross-platform**: Works on student laptops (Linux/Mac/Windows)

**Alternative considered**: matplotlib (too slow for 3D), plotly (web-based, limited 3D)

### Float32 Arrays
**Why**:
- **Memory efficiency**: 2x memory reduction vs float64
- **GPU compatibility**: Most GPUs optimized for float32
- **Adequate precision**: EM simulations rarely need double precision
- **Student hardware**: Fits larger problems on limited RAM

## Development Strategy: Staged Validation

### Why 1D → 2D → 3D?

**1D validates**:
- Leapfrog time stepping (H then E updates)
- CFL stability condition
- Boundary condition implementation
- Material interfaces (Fresnel reflection)

**2D TMz validates**:
- Curl operators (∇× implementation)
- Scene geometry tooling
- 2D visualization pipeline
- More complex boundary shapes

**3D validates**:
- Full Maxwell's equations
- Performance at target scales
- Memory management
- Complete workflow

**Benefits of staging**:
- **Incremental validation**: Each stage builds on validated foundation
- **Faster debugging**: Lower-dimensional problems easier to visualize/debug
- **Early demos**: Working simulator at each stage
- **Risk reduction**: Avoid "3D debugging nightmare"

### Correctness Locks

Each stage includes **quantitative validation**:
- **Numerical**: Reference vs optimized implementations match
- **Physical**: Theory vs simulation within tolerance
- **Stability**: Energy conservation, bounded growth
- **Boundary conditions**: PEC/PMC enforced correctly

## File Organization Rationale

### Core Structure
```
src/emwavesim/
├── core/           # Numerical engine
├── sim/            # Problem setup
├── viz/            # Visualization
└── app/            # User interface
```

**Why this structure**?
- **Import clarity**: `from emwavesim.core import Grid`
- **Dependency flow**: core → sim → viz → app (no circular dependencies)
- **Testing isolation**: Each layer tested independently

### Test Organization
```
tests/
├── test_kernel_1d.py      # Numerical correctness
├── test_fresnel.py        # Physics validation
├── test_kernel_2d.py      # (next stage)
└── test_*.py              # Feature-specific tests
```

**Why feature-based tests**?
- **Focused validation**: Each test validates one concept
- **Regression detection**: Changes break specific functionality
- **Documentation**: Tests serve as usage examples

## Performance Targets

### Grid Sizes: 80³-120³ cells
**Why this range**?
- **Student hardware**: Works on typical laptop (8-16 GB RAM)
- **Interactive performance**: ~10-30 FPS for real-time visualization
- **Educational scale**: Large enough for interesting physics, small enough to understand

### Memory Budget: ~1-4 GB
**Calculation**: 120³ × 6 fields × 4 bytes/field = ~414 MB for fields alone
**Additional**: Materials, visualization buffers, probe data

### Rendering Strategy: Selective Extraction
**Avoid**: Full-volume rendering every timestep (too expensive)
**Instead**: 
- Step N iterations per frame
- Extract only rendered data (slices, downsampled vectors)
- Optional isosurfaces of |E|
- Probe time traces

## CFL Condition and Stability

### Educational Value
**CFL display**: Shows CFL fraction in UI so students learn stability limits
**Automatic computation**: dt computed from dx, but user can override
**Safety factor**: Default 0.9 prevents instability from round-off

### Mathematical basis
```
CFL = c₀ * dt * √(1/dx² + 1/dy² + 1/dz²) < 1/√ndim
```

## Educational Scenes Library

### Five Canonical Problems
1. **Plane-wave polarization**: Linear, circular, elliptical
2. **Dielectric interface**: Fresnel reflection/transmission
3. **PEC cavity modes**: Standing waves, mode spacing
4. **Rectangular waveguide**: TE₁₀ mode, cutoff behavior
5. **Dielectric sphere**: Scattering, size parameter effects
6. **Dipole radiation**: Near vs far field (bonus)

### Why these scenes?
- **Textbook coverage**: Match standard EM curriculum
- **Progressive complexity**: From 1D to 3D phenomena
- **Quantitative validation**: Each has theoretical predictions
- **Visual impact**: Clear, intuitive physics demonstrations

## Validation Strategy

### Kernel Validation (Numerical)
- Reference implementations match optimized versions
- Random initial conditions, thousands of timesteps
- Array vs scalar material handling

### Physics Validation (Quantitative)
- Fresnel reflection coefficients within 5-10%
- Cavity mode frequencies vs analytical
- Waveguide cutoff vs theory
- Energy conservation over long runs

### Stability Testing
- CFL violation detection
- Energy growth bounds
- Boundary reflection minimization

## Future Extensions

### Performance
- **Numba JIT**: Re-enable once kernels stabilize
- **Taichi migration**: Consider for GPU acceleration
- **Memory optimization**: Reduce field storage if needed

### Physics
- **Dispersive materials**: Drude, Lorentz models
- **Nonlinear effects**: Kerr nonlinearity
- **Advanced boundaries**: Periodic, Bloch
- **Near-to-far field**: Radiation patterns

### Verification
- **Reference engine**: Optional Meep comparison
- **Standard problems**: Benchmark suite
- **Literature validation**: Published test cases

## Summary

This design prioritizes **educational clarity** and **incremental validation** over raw performance. The four-layer architecture separates concerns cleanly, while the staged development approach ensures each capability builds on a validated foundation. Technology choices favor rapid iteration and student accessibility over maximum speed.

The result is a simulator that teaches both the physics of electromagnetic waves and the principles of scientific computing, with quantitative validation ensuring credibility for university-level education.