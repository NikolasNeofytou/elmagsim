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

**Next.** Plates and bent wires (RWG basis on triangles), stored-energy matrices (Vandenbosch /
Gustafsson) and the current-optimisation bound Q_lb = min over currents of max(W_e, W_m) / P_rad
for a given shape.
