### Added

#### Tie coincident nodes while supports move in a 3D corotational analysis (2026-12-24)

The 3D solver now accepts EqualDOF ties between free global translations together with prescribed support translations, with or without uniform heating. Two pipes that meet at coincident nodes can stay joined while their anchors move. With a moving support, the solver still rejects ties at the moved node, on restrained axes, on rotations or at inclined supports, axes tied to two masters, and every other type of constraint.
