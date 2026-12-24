### Added

#### Solve ball joints next to revolute joints in a 3D frame (2026-12-24)

`solve_corotational_3d_revolute` now accepts EqualDOF constraints on the three translations of two coincident frame nodes, with all their rotations free, next to its revolute joints. The force of each ball joint is reported in the constraint forces. Each node belongs to one joint, and every other constraint is still refused.
