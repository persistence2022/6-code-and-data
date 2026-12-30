# Figure 1 data

## Reading the illustration

The editable method diagram is in `Figures/Figure_1_Methodology_final/Figure_1_Methodology.pptx` in the full article package. The archived drift panels and the 59 earthquake records enter separate analyses. The centrifuge measurements refer to a single pile. The jacket analyses and the layout comparison use simulated responses.

The following files are in `plot_data/Fig1`.

| File | Interpretation |
| --- | --- |
| joints.csv, members.csv, properties.csv | Cartesian coordinates in m, member connectivity, end section identifiers, elastic and shear moduli in Pa, density in kg/m³ and tube dimensions in m. Joint identifiers 16, 17 and 18 denote the pile heads. |
| pulse.csv | Two GeoNet horizontal acceleration components in m/s² at WTMC for earthquake 2016p858000. The 137 samples span 0.68 s about the peak horizontal resultant. The first component follows azimuth 242°. The sign of the second component at 332° is reversed to give the leftward direction. |
| rotation.csv | Common rotation of the two RPZ components for earthquake 2023p707798 at 1° intervals. Percent changes use the profile with the second interface at 8 m as the denominator. The curve uses moment_pct and 0.5 m pile elements. The dashed reference marks a 5% increase. |
| section.csv | Bending moments in N m at the 14 gauge depths in mm. The measured M2 moments are observed_Nm. The prediction from the surface calibration on M1 is reference_Nm. The comparison uses the same load cell force as in M1 at 2% of the pile diameter. Blank interval fields are unused. |
| widths.csv | Each row describes a separate measurement on pile 16 for earthquake 2013p124917 at TBAS. The inertial case uses a 5 m interface and a 0.5 m pile mesh. Moments are in MN m. The signal and target margins are dimensionless. The interval calculation uses before_low, before_high, union_low and union_high. The dots use target. |
| TBAS_profiles.csv | Static recovery for 769 profiles acting on the same three head histories at TBAS. The target is the larger resultant peak on piles 17 and 18. The last three columns give the peaks on pile 16 at 2.5, 6 and 19.5 m. All moments are in MN m. |
| counts.csv | Numbers of events, stations, supports, candidate profiles and archived drift ordinates. The nine calibration events form part of the original set of 25 earthquakes. |
| objects.csv | Native objects with selection names, groups, positions and bounding boxes in slide points before rotation, orientation and text. Physical coordinates are in the model files. |

## Quantities in the four panels

* Panel (a) uses the joint and member tables, the reference rotor data, the event counts and the two simultaneous WTMC components. Each component keeps all 137 samples in the illustrated window.
* Panel (b) shows the moment magnitudes in `Pile/Data and Code/plot_data/Fig5/moments.csv`. Both profiles receive the same head displacement and rotation. The chosen motion maximizes the absolute peak gap on the 0.125 m grid at 80% of the reference coupling. The M1 fit and M2 gauge values in `section.csv` form a separate equal-force comparison.
* Panel (c) uses `Direction/Data and Code/plot_data/Fig6/time_window.csv` for the 5 m interface. Tower drift and instantaneous maximum pile bending share the 67 to 76 s window on separate scales. The recovery array uses the row profile and column head history. The angle curve uses `rotation.csv`. The stress bar sums `Screening/Data and Code/plot_data/Fig16/scaled_peaks.csv` across six acceleration levels. The upper bound excludes 1270 cases and retains 230 for simultaneous load checks.
* Panel (d) shows the reading domain for the 6 m interface in event 2020p092995 at TUWZ. The horizontal and vertical offsets are in units of the error allowances for the 2.5 and 6 m gauges. In `Inference/Data and Code/plot_data/Fig14/TUWZ_6.csv`, code 0 denotes an empty set, code 1 denotes excessive width and code 2 denotes a precise interval covering the dynamic target. Each polygon combines adjacent cells of one class. The layout comparison uses `training.csv` and `same_tolerance.csv` from the same folder. The two counts apply to 50 evaluation events at all four interface depths. The common allowance is 238.7370 parts per million plus 151.4648 N m.

Paths to other studies start at the top of Data and Code. The full artwork package provides the selected numerical tables alongside the editable artwork.

## Additional single-depth intervals for TBAS

Run `python moment_ranges.py` with Python. The program reads the two TBAS tables relative to its own location. It uses the standard library and writes one CSV row per depth to standard output.

The relative reading allowance is 1%. The additive allowance is 0.1% of the largest 6 m signal on the initial grid of 13 profiles. At each depth, the program retains a profile if its predicted reading interval intersects the interval of admissible inertial readings. The reported range spans the smallest lower and largest upper target bounds over the retained profiles. Its endpoints can arise from different readings. Coverage of every possible reading requires a separate test. The comparison of paired layouts in the text uses the tolerance selected from the calibration events.

## Source material

The jacket coordinates, connectivity and section properties are reorganized from the [public jacket model](https://github.com/mmrocze2/IEA-15-240-RWT/tree/da77a393569b6c5ddf7aa424e5b0a92d37eba833/OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth) described by [Mroczek, Arwade and Lackner](https://doi.org/10.5194/wes-8-807-2023). Its licence is included with the geometry files. The reference turbine is described by [Gaertner et al.](https://doi.org/10.2172/1603478).

The earthquake identifiers refer to the [GeoNet catalogue](https://doi.org/10.21420/0s8p-tz38). The records come from the [GeoNet strong motion archive](https://doi.org/10.21420/x0md-mv58). The WTMC time window preserves the original sampling interval. The RPZ and TBAS results are structural calculations.

The measured moments derive from the two monotonic tests in the [MIDAS centrifuge dataset](https://doi.org/10.4121/d04edde3-c05d-4818-9f64-bf1a2f3f86a6.v1) by Huan Wang, Amin Askarinejad and Federico Pisanò, released through 4TU.ResearchData under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data article](https://doi.org/10.1016/j.dib.2026.113400) describes the instrumentation. Force matching and interpolation provide the gauge values for the plotted comparison.
