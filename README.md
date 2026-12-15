# ElMagSim - Educational Electromagnetic Waves Simulator

A 3D university-level educational electromagnetic waves simulator using FDTD (Finite Difference Time Domain) with the Yee scheme.

## Architecture

Four-layer design:
1. **Numerics Core** (`core/`) - Field arrays and update kernels
2. **Scenario Layer** (`sim/`) - Geometry, materials, sources
3. **Instrumentation Layer** (`sim/probes.py`) - Probes, slices, spectra, energy checks
4. **Visualization/UI Layer** (`viz/`, `app/`) - Rendering and interactive controls

## Development Roadmap

- [x] Project structure
- [ ] 1D FDTD kernel + validation
- [ ] 2D TMz kernel + validation
- [ ] Probes + FFT
- [ ] Slice rendering
- [ ] 3D vacuum kernel + validation
- [ ] PML boundaries
- [ ] Dielectric materials
- [ ] Five canonical scenes
- [ ] UI polish + documentation

## Installation

```bash
pip install -e .
```

## Usage

```bash
python -m emwavesim.app.main
```

## Method of moments (thin wires)

A frequency-domain thin-wire MoM solver lives in `src/emwavesim/mom/` (currents, input impedance, radiated power, Q). See [docs_mom.md](docs_mom.md).

## Validation

Each stage includes quantitative checks:
- Fresnel reflection vs theory
- Resonant cavity mode spacing
- Waveguide cutoff behavior
- Energy conservation
