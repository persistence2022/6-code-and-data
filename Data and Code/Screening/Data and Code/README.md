# Stress screening at jacket member ends

## Run the calculation

Keep the folders `Figures`, `Tables` and `Data and Code` together under the study folder. Use an environment with Python 3.12.16 and the packages specified in `requirements.txt`. The numerical workflow uses NumPy, SciPy and pandas. Matplotlib and Times New Roman supply the charts. The Windows EMF exporter also uses PDFium, Pillow and GDI. The supplied PowerPoint slide is the editable source for Fig. S18.

From the `Data and Code/Screening/Data and Code` directory, run the commands below in order. Each output path must be new or empty and outside the manuscript directory. Use standard Python execution with assertions enabled. No network requests are required.

```text
python -B study.py --test
python -B study.py --example --jobs 2 --output ../../../../Screening_Example
python -B study.py --jobs 4 --emf --output ../../../../Screening_Calculation
```

Omit `--emf` for PDF and SVG alone. Use one to eight workers. Each structural solve requests two numerical library threads. Reduce `--jobs` if memory is constrained. Each complete run computes the response from the accelerograms and model files. The output directory does not supply cached solutions.

The module tests cover normal stress on the circumference, modal combinations, acceleration scaling, the time recurrence against a matrix exponential, weighted medians against repeated rows and shared station weights. The eight-event example exercises the solve and prediction steps with a small calibration set. Only the full calculation produces the article estimates, sensitivity analyses and artwork.

To draw the charts and write the six tables directly from the supplied numbers, run

```text
python -B rebuild.py ../../../../Screening_Artwork --emf
```

The optional `--from-analysis` argument accepts a replacement `results` folder with the same fields. This operation reads the saved results without solving the equations of motion.

## Data and identifiers

- `input/selection.csv` describes the initial record set. The corresponding files in `external/dates` and `external/new` define additional dates and new stations. Read the event field as text. Within each folder use rows marked `retained` and join on the event identifier to the compressed GeoNet time series in `motions`. The archive links, member names and SHA-256 values identify the source records. The digest applies to the decompressed bytes.
- The observations consist of ground motions. The displacements, forces, stresses and threshold decisions are computed responses. The nine development records provide the calibration data. The evaluation sets contain 16 holdout events, 15 additional dates and 19 events at new stations. The `without_KUZ` subset omits one of the last 19 events. Exclude that subset when pooling evaluation cases.
- `input/reference` supplies the joint coordinates, member connectivity, sectional properties, condensed stiffness, tower files and the upstream licence. `input/soil` supplies the depth profiles. `external/source.json` identifies the blade data used in the inertia calculation. The reference files preserve their original technical identifiers.
- The label `model` identifies the support condition. The primary set contains Fix, Head, K80, P80d5 and P80d8. K75, P75d5 and P75d8 enter the expanded calibration comparison. Member and node numbers follow the input geometry. End 0 is the start node and end 1 is the finish node. For member 10 these are nodes 10 and 13.
- Internal quantities use metres, seconds, kilograms and newtons. The first horizontal channel is in metres per second squared. Catalogue values are in millimetres per second squared. A suffix of `_g` denotes a multiple of 9.80665 metres per second squared. Stress columns in MPa contain nominal normal stress. Columns D, R and J are dimensionless peak ratios. Presentation as percentages is confined to the indicated table columns.
- `original` equals one at the recorded amplitude and zero on the scale grid. The scale factor divides the target PGA by the recorded PGA. The subset with factors up to five includes attenuation. Event, support, component, amplitude and model variant together define a comparison. A first crossing is the earliest sample at or above 355 MPa. Blank passage times and negative location codes identify cases without a crossing.

## Calculation and comparisons

`config.json` sets the seed, structural discretization, damping, frequency cutoff, stress criterion, six acceleration levels and screening band. The supplied scripts and table definitions implement this design. Changes to the support set, sample definitions or threshold require the corresponding changes to the comparison and presentation rules.

1. `response.py` reads each record, checks its digest and sampling interval, builds the structure with `src/frame.py`, `src/pile.py` and `src/inertia.py`, then integrates the modes with `src/transient.py`. The main comparison uses the first horizontal component along Y, 2% damping, eight elements per member, one per tower segment, two per metre of explicit pile and a cutoff of 110 Hz. The linearly interpolated input returns to zero in one sample and is followed by 30 s of free motion. The paired GODS case uses the recorded first and second horizontal components along Y and X, respectively. The two header azimuths are 240 and 330 degrees.
2. Combine axial stress with the magnitude of the two bending stress components at the same end and sample. Maximize over 126 ends and all samples. Scale the incremental response to the stated threshold. The gravity calculation keeps the initial stress fixed. For modal sums and quadrature, obtain the absolute peak separately for each mode at each end. Combine modes at that end before maximizing over the ends.
3. `inference.py` fits a median log threshold separately by indicator and support using the nine calibration earthquakes. It uses the median direct to RSS stress ratio for the fitted modal combination. Average absolute log errors across supports within earthquakes, then give earthquakes equal weight. The sign of each contrast follows the method column minus the reference column. The 5000 draws per scheme use seed 20261222. The fixed scheme resamples evaluation events only. The event scheme also resamples calibration events. The station scheme uses common draws from the union of stations and refits the rule. Draws with an empty partition are replaced. The data include a separate deletion analysis.
4. `controls.py` evaluates the modal split, timing, gravity, mesh, damping, excitation direction, inertia and review policies. For equal review counts, rank cases by the absolute distance of the estimated stress ratio from one. The joint log indicator constrains the distortion weight to the closed unit interval. The full and restricted pools contain eight and five support types, respectively.
5. `bound.py` compares the sum of modal peaks with every end peak and scales the bound to the recorded and grid amplitudes. A sum strictly below 355 MPa at every end clears the case for the retained modes and sampling grid. All other cases require the simultaneous stress history.

## Locate the evidence

| Directory in results | Contents |
| --- | --- |
| response | Motion properties, 295 primary event and support pairs, 37 170 end peaks, 2065 passage cases including calibration, modal groups, control models and GODS histories |
| resampling | Fitted scales, event predictions, group metrics, paired contrasts, bootstrap draws, decisions and omitted stations |
| sensitivity | Modal ratios, timing and gravity, calibration extremes, convergence and alternative model choices |
| sites | Event concentration, station deletion, fixed calibration and joint resampling |
| operating | Review counts, equal budgets, stress errors, interval rules, threshold weights and modal upper bounds |

In a full run, `Calculation/results` contains the scientific outputs. `Calculation/generated` contains charts, table files and plotting data. The source directory holds the matching `results` and `plot_data`. The calibrated predictions file repeats the reduced station subset for comparison. The three disjoint evaluation groups give 250 support cases at recorded amplitudes and 1500 on the scale grid. The full bound table has 1750 rows. In the grid summary the numbers cleared and referred sum to 1500. The 91 crossings are among the 230 referred cases.

`Figures/Sources/figures.py` selects and transforms the data for each panel. `artwork.py` sets the common drawing conventions. The chart exports contain vector paths. The SVG files preserve text for editing. The schematic in `FigS18.pptx` uses native PowerPoint objects. The drawing program copies its matching exports because their geometry is fixed. `tables.py` writes the six table files at computational precision. The Word tables use publication rounding. Small numerical differences between linear algebra libraries can change nearly tied orderings. The physical units, comparison groups and threshold decisions determine the interpretation.
