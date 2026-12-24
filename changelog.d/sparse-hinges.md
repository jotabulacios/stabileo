### Changed

#### Use sparse tangents for large frames with revolute joints (2026-12-24)

The 3D corotational revolute solver projects element contributions directly into sparse storage. It reuses the symbolic factorization while the pattern stays fixed and checks positive stiffness at the initial and converged states. A regression checks the transmitted axial force and displacement of a 1,200-node hinged frame against the imposed extension.
