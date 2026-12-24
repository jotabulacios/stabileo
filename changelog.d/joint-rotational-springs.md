### Added

#### Ground rotational springs at the nodes of 3D revolute and ball joints (2026-12-24)

`solve_corotational_3d_revolute` now accepts grounded springs `krx`, `kry` and `krz` on either node of a revolute or ball joint. Their moments are reported in the reactions, apart from the moment the joint transmits. A support at a joint that restrains translation, holds a rotation rigidly, is inclined or prescribes a movement is still refused, and so is a sprung joint node that turns half a turn or more.
