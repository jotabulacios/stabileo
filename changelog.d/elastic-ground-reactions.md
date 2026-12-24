### Fixed

#### Spring reactions count toward 2D and 3D force balance (2026-12-24)

Linear 2D and 3D analyses now include ground springs in the equilibrium summary. A supported beam could previously report a missing reaction even though its individual support forces balanced the load. The summary now includes the spring contributions in global axes, including on inclined supports.
