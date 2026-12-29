# Seismic response of the jacket

## Inputs and outputs

Each earthquake supplies one paired comparison for a given axis, mesh, section spacing, coupling level and cutoff. The three selection files identify 59 events at 51 stations. Each retained file supplies the two filtered horizontal acceleration histories of one event. The 25 events in `input` include nine calibration events and 16 holdout events. The 15 events in `external/dates` and 19 in `external/new` extend the date and station coverage. The latter group also changes the magnitude range. Axes, depths, orientations, meshes and frequency cutoffs reuse these events.

One earthquake is the sampling unit. The site records are ground accelerations. Tower drift, head histories, bending moments and their maxima are computed structural responses. The static recovery calculations apply the profile operators to the dynamic head trajectories. A common record and coordinate convention are used for each comparison.

| Location | Quantity and use |
|---|---|
| `input/reference` | Jacket geometry, section properties, pile-head stiffness, tower and turbine parameters. The upstream model inputs retain their identifiers and licence. |
| `input/soil/layer_profiles.csv` | Matched soil profiles. The three lateral stiffnesses have units of MN per square metre. The depth of the first interface is 2 m. The explicit models use second interfaces of 5 and 8 m. |
| `selection.csv` and `motions` in each input group | Catalogue identifiers, station, source archive, archive member, uncompressed SHA-256 and the corresponding compressed GeoCSV files. Accelerations are in metres per second squared. |
| `config.json` | Physical parameters and solver defaults. Study-specific mesh and cutoff arguments in `earthquakes.py` override the defaults. The earthquake analyses use the recorded amplitudes. |
| `results` | Model response and angle tables, including the moment harmonics for the plotted events. The moment columns in the response files are in MN m. Coordinates below the mudline are positive in metres. |
| `derived` | Peak contrasts, log changes, exchange orders, depth and mesh comparisons, counts and intersections of directional intervals. |
| `plot_data` | Plot ordinates, response curves and event-level summaries for Figs. 6 to 8. |
| `../Figures/Sources` | Python source for the vector figures and their shared typesetting rules. |
| `../Tables/Table3.csv` | Unrounded summary statistics. The Word table rounds computed percentages for display. |

## Recreate the figures and table

Keep `Data and Code` and `Figures` side by side. Run the commands in this guide from `Data and Code/Direction/Data and Code` after extracting the complete package. Use a new output directory for each command that generates data. The examples place the outputs outside the manuscript directory. Python assertions must be enabled.

The numerical environment uses Python 3.12.16 and the packages in `requirements.txt`. The figures use Times New Roman. Use Windows with GDI and the listed PDFium binding for EMF output. Omitting `--emf` generates the PDF and SVG figures and Table 3.

```shell
python -B -X utf8 rebuild.py "../../../../artwork" --emf
```

This command copies the supplied numerical tables and source files to a separate tree. It derives the response contrasts, rebuilds Table 3 and generates the plotted data. It draws the figures from the numerical values. The output directories are `Data and Code/derived`, `Data and Code/plot_data`, `Tables` and `Figures`. The optional EMF step also produces playback diagnostics outside the supplied materials.

## Recalculate the response from the recorded motions

The scripts use local paths resolved from the entry point. Each modal solution starts from rest. The input varies linearly between 5 ms samples and returns to zero in one further step. The transient calculation includes 30 s of free vibration and a damping ratio of 0.02. The structural cutoff refers to retained modal frequencies. It does not filter the input. The analysis is deterministic. The small analytic tests fix their own random states. Use one worker if memory is limited.

```shell
python -B -X utf8 earthquakes.py test "../../../../analytical"
python -B -X utf8 earthquakes.py single "../../../../single" --workers 2
python -B -X utf8 compare.py single "../../../../single"
python -B -X utf8 earthquakes.py mesh "../../../../members" --workers 2
python -B -X utf8 compare.py mesh "../../../../members"
python -B -X utf8 earthquakes.py sensitivity "../../../../rpz" --workers 2
python -B -X utf8 compare.py sensitivity "../../../../rpz"
python -B -X utf8 sections.py "../../../../peaks"
python -B -X utf8 compare.py sections "../../../../peaks"
python -B -X utf8 earthquakes.py critical "../../../../angles" --workers 2
python -B -X utf8 compare.py critical "../../../../angles"
python -B -X utf8 earthquakes.py resolution "../../../../spacing" --workers 2
python -B -X utf8 compare.py resolution "../../../../spacing"
```

| Calculation | Response and comparison |
|---|---|
| `test` | Analytic angular extrema, a known angular fraction, modal propagation and peak bounds on dense time samples. |
| `single` | First component along one axis. The 386 structural solutions give 252 paired comparisons. Two rows can refer to a single pair of solutions sampled at different section spacings. The WTMC extracts cover 67 to 76 s. |
| `mesh` | Two coupling levels for the original 25 events along Y with 16 elements per jacket member and a pile element length of 0.5 m. Compare with the corresponding eight-element cases in `single_axis.csv`. |
| `sensitivity` | RPZ under the first component along Y at the lower coupling. Eight combinations of mesh and cutoff give 14 rows after sampling at the specified depth spacings. |
| `sections` | Independent extraction of the governing pile, depth and time from the modal displacements on the 0.5 and 0.25 m pile meshes. The program scans all three piles over 65 m and stores the governing neighbourhood of pile 16 from 5 to 7 m. Sample indices start at zero. |
| `critical` | Paired rotations of RPZ, WCDS, GRZ and FXBS event 2020p391429 on the 0.125 m pile mesh. Includes the intermediate member resolution for GRZ. For the 16-element jacket at 110 Hz, the direct check uses 31.37° and the original sample times. |
| `resolution` | Nine events with 12 elements per member at 110 Hz, nine with 16 elements per member and 0.0625 m pile elements at 110 Hz, and four with the latter mesh at 200 Hz. The GRZ case with 12 elements per member also occurs in `critical`. |

For the full paired sweep use the following commands in a separate output tree.

```shell
python -B -X utf8 earthquakes.py rotations "../../../../rotations" --workers 2
python -B -X utf8 compare.py rotations "../../../../rotations"
```

The rotation sweep includes all 59 events on the 0.125 m pile mesh at 80, 110, 150 and 200 Hz with 16 elements per member. It also includes the 59 events at 110 Hz with eight elements per member and the 12-element GRZ case. The `all` task combines `single`, `mesh`, `sensitivity`, `rotations` and `resolution`, with one copy of the shared GRZ calculation. The `test` and `sections.py` checks run separately. `compare.py all` compares these outputs with the supplied tables. A full sweep requires substantially more computation than a figure rebuild.

## Comparison rules

The fields `family`, `nf`, `ns` and `cut` denote 100 times the coupling multiplier, elements per member, pile elements per metre and the structural cutoff in hertz. The axis label refers to application of the first recorded component in the single-component analysis. In a rotation, the first component acts along X at zero angle. The azimuths determine the sign of the second channel. A positive angle rotates the entire horizontal pair counterclockwise. The two models use the same physical angle.

For a peak, divide the 5 m value by the 8 m value, subtract one and multiply by 100. The joint criterion uses an absolute drift change no greater than 1% and an absolute moment change strictly greater than 5%. The recovered quantities `Mij_MNm` use the soil profile indexed by i and the trajectory indexed by j. The fields `profile`, `trajectory`, `dynamic` and `total` are natural log contributions. In `exchange_orders.csv`, the columns `fixed5_pct` and `fixed8_pct` compare two profiles at a common head trajectory. The field `own_pct` compares the two static recoveries at their respective trajectories. The event-level decisions use the unrounded values.

Each angular arc is stored in degrees on a half turn. For the doubled phase in radians, coefficients a, b and c multiply one, the cosine and the sine, respectively. The resulting value is a squared response. The `interior_pass` label applies to the interior of the stated interval. Exact equality with the moment threshold fails the strict test. Shared interval endpoints have zero angular measure. A directional fraction is a fraction of 180°. The `lo` and `hi` columns bound the effect of time interpolation for the retained modes and sampled sections. The modal time subdivision uses a relative tolerance of 1e-7. The joint classification also uses extrema to detect equality at isolated angles.

In the paired output, `modal_properties.csv` repeats the larger of the two relative peak differences in the two channel rows for each directly rotated case. The compact table `results/rotated_input.csv` retains one such value per event and profile. The two rows describe one comparison. The supplied `results/moment_arcs.csv` contains the active moment coefficients used to draw the five response curves for Fig. 8(c), (d) and (f).

The comparison program matches identifiers before comparing values. It checks discrete indices and classifications exactly. Absolute tolerances for single-component response entries and directional summaries are 1e-9 and 1e-8 in the stored units. Angular endpoints allow 2e-6 degrees and the intersection percentages allow 2e-7 percentage points. These checks assess numerical agreement. They do not quantify physical uncertainty.

## Input references

The [public jacket model](https://github.com/mmrocze2/IEA-15-240-RWT/tree/da77a393569b6c5ddf7aa424e5b0a92d37eba833/OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth) supplies the reference connectivity, section properties and head stiffness. The head coordinates are three translations followed by three rotations. The input files use metres, newtons, newton metres and radians. The linear frame and pile solvers use these inputs directly. Running OpenFAST is unnecessary.

- [Jacket and foundation definition](https://doi.org/10.5194/wes-8-807-2023)
- [IEA 15 MW offshore reference wind turbine](https://doi.org/10.2172/1603478)
- [GeoNet Aotearoa New Zealand Earthquake Catalogue](https://doi.org/10.21420/0s8p-tz38)
- [GeoNet Aotearoa New Zealand Strong Motion Data Products](https://doi.org/10.21420/x0md-mv58)
