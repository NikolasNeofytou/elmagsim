# Method of moments for thin wires (`emwavesim.mom`)

Added Dec 2026 so the simulator can compute **currents on wires**, the first step toward
antenna physical bounds (the Hypatia lab's EM-bounds line). FDTD stays the core of elmagsim;
this is a separate frequency-domain solver.

**What it does.** A straight, centre-fed thin wire: Galerkin MoM with triangle basis functions,
mixed-potential EFIE, reduced thin-wire kernel with the 1/R part integrated in closed form. Feeds:
magnetic frill (default, converges) or delta gap. Outputs: currents, input impedance, radiated
power by far-field integration, and Q from the impedance (Yaghjian–Best).

**Checks** (`tests/test_thinwire_mom.py`, 8 tests): input power = radiated power (independent
far-field integral) to 10⁻⁴; symmetric Galerkin matrix; half-wave resonance at 0.47–0.48 λ with
R ≈ 72 Ω for a = 0.001 λ (textbook); frill impedance converges with segments; Q converges and
never falls below Chu; thicker wires have lower Q; broken twins (segments shorter than the radius,
a flipped charge term) are caught.

**First result.** Thin straight dipoles sit **5× to 30× above the Chu limit**: 29× for
a = 10⁻⁴ λ at ka = 0.16, 4.9× for a = 5×10⁻³ λ at ka = 1.26 (`demo_mom_q.py`). Most of that gap is
expected to be shape (a thin wire fills little of its sphere), which is what shape-specific bounds
would measure.

**Shape bound (`bounds.py`).** Stored-energy matrices X_e, X_m (Vandenbosch 2010 form) and the
dual current-optimisation bound Q_lb = max over ν of min over currents of
I^H(νX_e + (1−ν)X_m)I / I^H R I: the lowest Q any axial current on the same wire can have.
Checks (`tests/test_mom_bounds.py`, 9 tests): X_m − X_e equals Im Z; Q from the energies of the
solved current matches the impedance Q within 3% (two independent scorers); Chu < bound ≤ fed
dipole; the bound converges; dropping the sin(kR) energy terms (a broken twin) is caught.

**Result: the gap is mostly shape.** A centre-fed thin dipole is only **1.05–1.5×** above the
bound for its own shape, while that shape bound sits **5–21×** above Chu (`demo_mom_q.py`). So a
thin straight wire is nearly as good as any current on that wire can be; the Chu sphere is the
loose part.

**Plates (`rwg.py`).** RWG method of moments on planar triangle meshes: closed-form 1/R
integrals over each source triangle (Wilton et al. 1984, in-plane case), 7-point quadrature,
delta-gap feed across a strip, far-field power, the same stored-energy matrices and bound.
Meshes: any union of grid cells (strips, plates, meanders) and ring-Delaunay disks.
Checks (`tests/test_mom_rwg.py`, 8 tests): closed-form integrals vs brute force; power balance
1.0002; a strip of width w matches the wire solver at radius w/4 (Z within 5%, bound within 3%);
energy Q = impedance Q within 2%; the disk bound converges to the polarisability limit
Q·(ka)³ → 3π/4 (6 rings 2.46, 10 rings 2.41, extrapolated ≈ 2.39 vs 2.356); disk < plate < strip,
all above Chu; a broken twin (no closed-form 1/R term) is caught.

**Result: shape bounds for planar antennas in the same sphere** (`demo_mom_plates.py`), as
multiples of Chu:

| shape | ka = 0.3 | ka = 0.5 |
|---|---|---|
| disk (fills the circle) | 2.37× | 2.19× |
| square plate (inscribed) | 4.38× | 3.99× |
| meander inside that square | 6.31× | 5.61× |
| strip 2a × 2a/50 | 15.3× | 13.4× |

So even the best planar shape sits about 2.2× above Chu, and the "gap above Chu" of a real
planar antenna is mostly fixed by its outline before any design choice.

Published check: a rectangle with L/W = 2 gives (ka)³·Q_lb = 4.44, 4.38, 4.34, 4.32 on 12×6 to
24×12 meshes, against 4.3 in Capek et al., "Optimal planar electric dipole antennas" (IEEE AP
Magazine 2019, arXiv 1808.10755), Table I. This bound is the floor used for planar designs in
hypatia's antenna ledger (project 27).

Note: two older FDTD tests (`test_air_glass_interface`, `test_vacuum_propagation_stable`) fail
with and without this work; the MoM code does not touch the FDTD modules.
