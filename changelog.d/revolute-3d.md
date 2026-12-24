### Added

#### Carry a revolute joint axis through a finite turn (2026-12-24)

The new Rust entry point `solve_corotational_3d_revolute` joins coincident free ends of frame members. It reports the relative turn, current axis, force and moment for each joint. This dense solver is for small systems with separate node pairs and no other constraints or connectors.
