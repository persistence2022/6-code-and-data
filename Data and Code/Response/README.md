# Moment recovery, inertia and gauge allocation

Run the commands from the parent `Data and Code` directory in the Python environment specified by the main guide. Each destination must be new and outside the article tree. The first command exercises the numerical modules on short examples. The second evaluates all comparisons, creates the figures and writes the underlying tables. On Windows add `--emf` for the enhanced metafiles. Install Times New Roman before rendering.

```text
python -B -X utf8 reproduce_article.py "../../SmallExample" --mode example
python -B -X utf8 reproduce_article.py "../../LocalResponse" --mode response --workers 3
```

Output is under `Response/results` and `Response/art` in the destination. The `plots` mode of the article driver rebuilds the figures from the supplied results. The `full` mode includes the numerical comparisons. The response calculation uses retained model inputs and head histories from the neighbouring study folders. The histories mode in the main guide checks the reconstructed response data against the compact inputs. That mode requires both motion archives.

## Inputs and outputs

| Module | Input | Result |
| --- | --- | --- |
| `static_recovery.py` | Layer moduli and head matrices from Pile | Polygon distances, mesh convergence, peak depth and increment in `static` for Section S9.1 |
| `mass.py` | The frame, pile matrices and measured ground acceleration components used by Screening | Two interface depths, three mass models, two damping ratios and 59 earthquakes in `mass` for Section S9.2 |
| `observations.py` | The Direction, Inference, Compatibility, Centrifuge and Screening results | Paired ground motions, station resampling, equal-force comparisons and sampled stress counts in `observations` |
| `roles.py` | Compressed head trajectories, dynamic pile peaks and the 769-profile recovery operators from Inference | Calibration, layouts and event counts in `roles` for Section S9.3 |
| `margin.py` | Signal library and dynamic targets from Inference and the compatibility decisions | Shallow allowance multipliers and contact thresholds in `margin` for Section S9.4 |
| `summaries.py` | The preceding results and section properties from Pile | Tables S27 to S29, ranges by earthquake, joint counts, recovery thresholds and equivalent strain in `aggregates` |
| `plates.py` and `render.py` | The numerical results | Figure 15 and Figures S38 to S41, with the plotted data |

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
