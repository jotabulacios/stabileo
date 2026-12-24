### Fixed

#### Wind loads ending at an inclined member tip (2026-12-24)

A distributed load ending at the rounded member length could be rejected on a Mac when both length calculations rounded down. The solver checks the adjacent floating-point endpoint against the squared length with compensated arithmetic. Loads extending beyond the member and intervals that cannot preserve the resultant and first moment still fail validation.
