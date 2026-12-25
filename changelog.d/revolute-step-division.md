### Fixed

#### 3D revolute solves divide load increments that Newton cannot take whole (2026-12-24)

`solve_corotational_3d_revolute` now divides a load increment that does not converge, or that lands on another branch, into parts down to 1/64 of it. Every part has to meet the caller's tolerance and the stability check, and `max_iter` applies to each attempt. A residual that stalls above the tolerance because the displacements are rounded, as happens next to very short stiff members, is still refused, and the error now says so.
