### Fixed

#### Preserve small changes of translation across stiff members at 3D revolute joints (2026-12-24)

The joint solver keeps the low part of each translation update and uses the relative travel across each member for equilibrium, reactions and member forces. An intermediate Newton step with an indefinite tangent can use a sparse signed factorization after a residual check. Failed steps still fall back to pivoted LU within the existing size limit. Converged states still require positive stiffness.
