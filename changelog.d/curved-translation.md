### Added

#### Move supports along a curved path in a 3D corotational analysis (2026-12-24)

The new Rust entry point `solve_corotational_3d_curved` takes the offset of each support path from its straight line at half the ramp. A long arm can then swing close to its arc instead of being compressed along the chord. The final positions are the prescribed ones, and a ramp that does not finish is an error.
