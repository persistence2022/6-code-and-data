# Figure 1 data

## Reading the illustration

The PowerPoint slide in `../../../Figures/Sources/Fig1.pptx` shows the jacket, a separate centrifuge pile and three comparisons. The two WTMC components share an amplitude scale. The M1 calibration and M2 comparison use a separate scale for bending moments. Files in `plot_data/Fig1` contain the values and drawing coordinates.

| File | Interpretation |
| --- | --- |
| joints.csv, members.csv, properties.csv | Cartesian coordinates in m, member connectivity, end section identifiers, elastic and shear moduli in Pa, density in kg/m³ and tube dimensions in m. Joint identifiers 16, 17 and 18 denote the pile heads. |
| pulse.csv | Two GeoNet horizontal acceleration components in m/s² at WTMC for earthquake 2016p858000. The 137 samples span 0.68 s about the peak horizontal resultant. The first component follows azimuth 242°. The sign of the second component at 332° is reversed to give the leftward direction. |
| rotation.csv | Common rotation of the two RPZ components for earthquake 2023p707798 at 1° intervals. Percent changes use the profile with the second interface at 8 m as the denominator. The illustration uses moment_pct and 0.5 m pile elements. |
| section.csv | Bending moments in N m at the 14 gauge depths in mm. The measured M2 moments are observed_Nm. The prediction from the surface calibration on M1 is reference_Nm. The comparison uses the same load cell force as in M1 at 2% of the pile diameter. Blank interval fields are unused. |
| widths.csv | Each row describes a separate measurement on pile 16 for earthquake 2013p124917 at TBAS. The inertial case uses a 5 m interface and a 0.5 m pile mesh. Moments are in MN m. The signal and target margins are dimensionless. The plotted ranges use before_low, before_high, union_low and union_high. The dots use target. |
| TBAS_profiles.csv | Static recovery for 769 profiles acting on the same three head histories at TBAS. The target is the larger resultant peak on piles 17 and 18. The last three columns give the peaks on pile 16 at 2.5, 6 and 19.5 m. All moments are in MN m. |
| counts.csv | Numbers of events, stations, supports, candidate profiles and archived drift ordinates. The nine calibration events form part of the original set of 25 earthquakes. |
| objects.csv | Native slide elements with coordinates in points and colours in hexadecimal RGB. Coordinates encode the slide layout. The physical quantities are in the other tables. |

## Recovering the three intervals

Run `python moment_ranges.py` with Python 3. The program reads the two TBAS tables relative to its own location. It uses the standard library and writes one CSV row per depth to standard output.

The relative reading allowance is 1%. The additive allowance is 0.1% of the largest 6 m signal on the initial grid of 13 profiles. At each depth, the program retains a profile if its predicted reading interval intersects the interval of admissible inertial readings. The green bar spans the smallest lower and largest upper target bounds over the retained profiles. Its endpoints can arise from different readings. Coverage of every possible reading requires a separate test. The comparison of paired layouts in the text uses the tolerance selected from the calibration events.

## Source material

The jacket coordinates, connectivity and section properties are reorganized from the [public jacket model](https://github.com/mmrocze2/IEA-15-240-RWT/tree/da77a393569b6c5ddf7aa424e5b0a92d37eba833/OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth) described by [Mroczek, Arwade and Lackner](https://doi.org/10.5194/wes-8-807-2023). Its licence is included with the geometry files. The reference turbine is described by [Gaertner et al.](https://doi.org/10.2172/1603478).

The earthquake identifiers refer to the [GeoNet catalogue](https://doi.org/10.21420/0s8p-tz38). The records come from the [GeoNet strong motion archive](https://doi.org/10.21420/x0md-mv58). The WTMC time window preserves the original sampling interval. The RPZ and TBAS results are structural calculations.

The measured moments derive from the two monotonic tests in the [MIDAS centrifuge dataset](https://doi.org/10.4121/d04edde3-c05d-4818-9f64-bf1a2f3f86a6.v1) by Huan Wang, Amin Askarinejad and Federico Pisanò, released through 4TU.ResearchData under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data article](https://doi.org/10.1016/j.dib.2026.113400) describes the instrumentation. Force matching and interpolation provide the gauge values for the plotted comparison.
