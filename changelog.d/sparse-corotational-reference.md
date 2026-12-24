### Changed

#### Reduce memory use for large 3D corotational frames (2026-12-24)

The initial stiffness check uses sparse assembly from 64 total degrees of freedom and releases the matrix before the first load step. The same rank and rounding checks apply. The load vector still excludes the uniform temperature term already carried by the rotating elements.
