# Moment recovery, inertia and gauge allocation

Run the commands from the parent `Data and Code` directory in the Python environment specified by the main guide. Each destination must be new and outside the article tree. The first command exercises the numerical modules on short examples. The second evaluates all comparisons, creates the figures and writes the underlying tables. On Windows add `--emf` for the enhanced metafiles. Install Times New Roman before rendering.

```text
python -B -X utf8 reproduce_article.py "../../SmallExample" --mode example
python -B -X utf8 reproduce_article.py "../../LocalResponse" --mode response --workers 3
```

Output is under `Response/results` and `Response/art` in the destination. The `plots` mode of the article driver rebuilds the figures from the supplied results. The `full` mode includes the numerical comparisons and uses their outputs for the two independent numerical checks. The response calculation uses retained model inputs and head histories from the neighbouring study folders. The histories mode in the main guide checks the reconstructed response data against the compact inputs. That mode requires both motion archives.

## Inputs and outputs

| Module | Input | Result |
| --- | --- | --- |
| `static_recovery.py` | Layer moduli and head matrices from Pile | Polygon distances, mesh convergence, peak depth and increment in `static` for Section S9.1 |
| `head_control.py` | Two stiffness families with 13 interfaces each | Unit-load moment coefficients, interpolation bounds and critical load ratios in `head` for Figure S38 |
| `head_envelopes.py` | Pile-head motions from Inference, two pile meshes and four generating interfaces | Envelope ratios, section bounds, instantaneous and dynamic comparisons in `head` for Figure S38 |
| `history_envelopes.py` | Full motion archives and depth operators from Inference | Direct scan of 521 sections at each time sample in `history_peaks.csv` |
| `section_equilibrium.py` | Independent load boundary conditions, depth profiles and transfer solution | Stationary sections and contact ratios in `boundary/section_extrema.csv` |
| `mass.py` | The frame, pile matrices and measured ground acceleration components used by Screening | Two interface depths, three mass models, two damping ratios and 59 earthquakes in `mass` for Section S9.2 |
| `observations.py` | The Direction, Inference, Compatibility, Centrifuge and Screening results | Paired ground motions, station resampling, equal-force comparisons and sampled stress counts in `observations` |
| `roles.py` | Compressed head trajectories, dynamic pile peaks and the 769-profile recovery operators from Inference | Calibration, layouts and event counts in `roles` for Section S9.3 |
| `margin.py` | Signal library and dynamic targets from Inference and the compatibility decisions | Shallow allowance multipliers and contact thresholds in `margin` for Section S9.4 |
| `summaries.py` | The preceding results and section properties from Pile | Tables S27 to S29, ranges by earthquake, joint counts, recovery thresholds and equivalent strain in `aggregates` |
| `peak_location.py` | M1 and M2 surface measurements, force and 14 gauge depths | Peak locations and bending profiles for sampled and continuous fits in `location` for Section S5.2 |
| `position.py` | Moment profiles, layered moduli, mass results and allocations | All pairs of interface depths, threshold counts and station contrasts in `contrast` for Section S9.5 |
| `motion_error.py` | Frozen calibration and the simulated head trajectories and moments from Inference | Fixed gains, gain bands, instrument floors and Table S30 in `gain` for Section S9.6 |
| `integration.py` | Assembled Screening matrices, earthquake inputs and the paired mass results | Alternative modal solutions and contrasts in `integration` for Section S9.2 |
| `boundary.py` | Pile properties, layer profiles, nominal head matrices and the Inference data | Sparse boundary solutions, polygon distances and gain bounds in `boundary` for Sections S9.1 and S9.6 |
| `plates.py` and `render.py` | The numerical results | Figure 15 and Figures S38 to S43, with the plotted data |

Read event identifiers, station codes and layout tags as strings. Tables store unrounded numerical outputs. Horizontal lengths and depth use metres. The static calculation uses MN and MN m. The dynamic bending columns marked `MNm` are in MN m. Columns ending in `pct` use percent. The suffixes 5 and 8 refer to second-interface depths. The baseline is the 8 m profile. Modal calculations use the first horizontal component along the symmetry axis. A single earthquake contributes paired results across profiles, damping and mass settings.

The default numerical checks use double precision. For the reference mass and damping, the maximum accepted relative difference between direct response and the common Direction calculation is 0.0000001. The two implementations of signal recovery use a relative tolerance of 0.0000000001 with an absolute allowance of 0.0000000000001 MN m. The two sampling calculations resample stations with replacement in 20 000 draws using NumPy default random generators seeded with 8433 for bending and 8181 for the paired gauge comparison.

## Reading the allocation tables

The three pile identifiers are 16, 17 and 18. The column `gauge` identifies the monitored pile. The target `other` is the larger dynamic peak on the two uninstrumented piles and `pile18` fixes the target on one pile. The candidate sensors are at 2.5, 6, 19.5 and 20 m below the mudline. The 0.5 and 0.25 m solutions are evaluated on common sections at 0.5 m spacing. Calibration uses the endpoint profiles of nine earthquakes on the 0.5 m mesh. The 50 evaluation events each have four generating profiles on each mesh.

* `frozen` uses the pile 16 allowances and instrument settings.
* `recalibrated` estimates model allowances from the same nine events after changing the allocation. Instrument tolerance and floor are held fixed.
* `redesigned` also resets the scale and takes half the smaller of the two best calibration ceilings.
* `pooled` uses the larger of the two measured-pile signal allowances at each depth for the fixed target on pile 18.

The entries of `roles/calibration.csv` record calibration by pile and target. The instrument parameters in this file are the values obtained by sizing from that calibration. For fixed-instrument comparisons the controlling tolerance and floor come from `Inference/Data and Code/results/common_tolerance.csv`. The scale is one tenth of the median reference signal. Each relative allowance includes 32 machine epsilons to retain equality at a calibration endpoint. The signed `bound_ppm` and `fixed_scale_ppm` columns of `roles/layouts.csv` give the first precision conflict at the recalculated and original scales. A nonpositive value means conflict at zero. A tie selects the first pair in the listed depth order. The `selected` column marks the rule for the two-pile target. The fixed single-pile target compares the specified layouts directly.

A precision pass requires the largest compatible relative radius to be at most 1%. A coverage pass requires the target to be supported at every reading in the dynamic reading box. A joint pass requires both. Event counts take the minimum indicator across all four generating interfaces. The `other` comparisons for piles 17 and 18 are reflections. The `gained` and `lost` columns compare the pair with 6 m alone. The `different_from_shallow` column counts changes from 2.5 m alone.

The thresholds in `margin/critical_events.csv` concern the 41 earthquakes on each mesh for which the deep gauge alone provides target coverage. The coverage threshold is bracketed by `coverage_lower` and `coverage_upper`. The precision ceiling is exclusive. Infinite ceilings indicate that no conflicting pair can overlap at 6 m. In `aggregates/instrument.csv`, the reference signal is either zero or the calibration median. Equivalent outer-fibre strain assumes uniaxial elastic bending in the specified tubular section.


## Peak location and controlled comparisons

The matching force at 6% of the pile diameter comes from M1. Each force definition gives a separate interpolation of M2. For each definition, `location/maxima.csv` distinguishes the maximum on the fourteen gauge depths from the continuous maximum of the fitted pile. Model depths are measured in mm from the surface. To obtain mean shear, subtract the moment at 30 mm from the moment at 24 mm and divide by their distance in metres. Half the absolute difference in the two measured moments is the smallest common bound on errors at both gauges that can cancel the measured difference. This bound is a cancellation threshold.

In `contrast/paired_positions.csv`, divide the peak at `b_m` by that at `reference_m`, subtract one and multiply by 100. The overall peak covers all three piles. The other peak covers piles 17 and 18. Element length and section spacing have separate columns. In `thresholds.csv` the first two count columns require a drift change of at most 1% in magnitude and an overall peak increase strictly above the threshold. The last two apply the bending threshold to the target alone. In `station_ranges.csv` draw entire stations with replacement 50 000 times. A single NumPy default generator with seed 426190 draws 51 stations for the median change and then 45 for the mean difference in joint success. Weights within a station sum to one. Calibration is fixed.

## Head motions and instrument error

The prescribed head motions in the inverse calculation have one gain on pile 16 and one common gain on piles 17 and 18. Each multiplies all translations and rotations in both planes. In `gain/specified_cases.csv`, the two bias columns are percentages added to unity after division by 100. In the floor comparison, only the absolute error changes. The column `floor_ue` is the corresponding uniaxial outer-fibre strain in microstrain. The model allowances, relative instrument tolerance and dynamic signals and targets are unchanged. In Table S30 a change counts any reversal of the joint decision for an earthquake and a generating interface relative to the zero bias case on the primary mesh.

In `gain/uniform_cases.csv`, each gain ranges independently from unity minus to unity plus the stated percentage. The same bounds apply at every generating depth. Precision uses the lowest signal gain. Coverage uses a union of rectangles valid throughout each gain box. If this union is insufficient, a point with incomplete coverage demonstrates failure. Otherwise the longest side is bisected. The last two columns give one such pair of gains when coverage fails and are empty for full coverage. A positive guard of 1e-10 shrinks the common rectangles and the negative guard expands the rectangles used to identify a failure. An unresolved box interrupts the calculation. Counts over four generating depths use the smallest binary indicator for each earthquake. Both meshes use a common 0.5 m section spacing for inference.

## Alternative calculations

Run the following commands in the parent directory. The first command solves the cases at GODS, GRZ and KUZ. The second uses all 59 events under each of the six mass and damping combinations. The last uses the compact trajectories, the layer data, the stored peak contrasts and the gain cases. Each mode accepts a new destination.

```text
python -B -X utf8 reproduce_article.py "../../ShortModes" --mode pilot --workers 3
python -B -X utf8 reproduce_article.py "../../Modes" --mode integration --workers 4
python -B -X utf8 reproduce_article.py "../../Bounds" --mode bounds
```

For the same assembled matrices, the complete generalized eigensystem is filtered at 110 Hz. A complex recurrence integrates the linearly varying acceleration by Gauss quadrature at 16 nodes. The difference in coefficients from ten nodes is recorded in `gap10vs16`. In `integration/responses.csv`, the three columns beginning with `dr` are relative differences. The displacements enter the drift ratio and the two moments use MN m. The peak differences in `pairs.csv` use percentage points. The comparison requires a maximum relative response difference below 0.0001 and identical joint decisions.

The sparse calculation joins neighbouring state vectors and imposes both end conditions. The head stiffness entries are in MN per metre, MN and MN m. The peak and section differences use the common head work normalization in the article. The second coverage calculation divides the gain boxes into four parts with a guard of 1e-9, sweeps in the opposite coordinate order and checks the reported failure points. The `boundary/bands.csv` table lists the resulting decisions. The `bounds` mode also compares every specified perturbation with the corresponding classification. The two layouts and all four generating depths are fixed throughout.

## Static load ratios

Use the component order of Eq. (3). The applied shear and couple equal the negatives of the corresponding internal resultants at the head. The two columns in `head/sections.csv` are moment per unit positive shear in m and moment per unit positive couple without dimensions. The last column is the signed sum for 1 MN and 2 MN m. Rows are 0.125 m apart. The example mode uses the endpoint profiles. The response mode uses all 26 profiles.

In `head/critical_arms.csv`, the couple divided by positive shear has units of m. The lower and upper critical ratios describe depth sampling at 256 and 1024 steps per metre. The lower bound uses sampled sections and the upper bound includes interpolation error. Peak bounds use the same sections under the specified combined load. The column `critical_node_m` locates the contact on the discrete grid. The contact under the critical ratio and the governing depth at a ratio of 2 m generally differ. The column `head_controls` refers to the test at 2 m. The column `other_upper_m` bounds the critical ratio outside intervals where the unit shear and unit couple give strictly positive and negative moments, respectively.

`head/head_envelopes.csv` contains one row per earthquake, pile, mesh and generating interface under single-component excitation along the symmetry axis. `ratio_m` divides the maximum equivalent head moment by the maximum equivalent shear. These forces come from the common static stiffness and the motion in each run. `lower_all` minimizes the bound on peak bending relative to the head peak over the 13 interfaces at 80% coupling. `lower_own` uses the generating interface. `at_head_max` and `static_ratio` use the instant of peak equivalent head moment and all sampled times, respectively. Both use 521 depths and divide by the same maximum equivalent head moment as the lower bounds. `dynamic_ratio` uses the direct dynamic peak divided by the direct dynamic head peak on that mesh. Sample indices start at zero. `head/head_example.csv` gives the static moment magnitudes for event 1612426 on pile 16 at the 5 m interface on the 0.5 m mesh, relative to the peak equivalent head moment.

The bounds mode also imposes the two unit loads directly with a free toe. In `boundary/section_extrema.csv`, the two interior locations come from stationary values of the ratio and of the positive moment respectively. The last column gives the larger of the two maximum coefficient discrepancies, each divided by its own maximum absolute magnitude. This calculation compares profiles at matching interfaces. The error tolerance for each normalized influence response is 1e-8. The comparison of extrema allows an additional 1e-8 m or 1e-8 MN m beyond the interpolation bounds for arithmetic differences.

In `history_peaks.csv`, `head_closure` is the absolute relative difference between the recovered static head peak and the peak from the prescribed matrix. The four static quantities use the latter peak as denominator. At every pile and load case, the lower bound for the generating interface must stay below the recovered ratio within an absolute tolerance of 2e-10. The `histories` mode uses the motion archives. The `full` mode reconstructs motions from the numerical solution and tests the same quantities against `Response/results/head/head_envelopes.csv` from the response calculation.

In the mass comparison, the raw labels `point`, `rotor` and `wet` identify Point, Rotor and Both in Fig. S39 and Table S27. Both combines the rotor and nacelle inertia matrix with the water and marine growth terms. The water and growth terms alone define Wet in Fig. S4.
