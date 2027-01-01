# When does foundation equivalence preserve local demand in jacket-supported offshore wind turbines?

## Reproducing the article

Start in `Data and Code` after cloning the repository or extracting the archive. Keep the directory structure intact. In an active 64-bit CPython environment, install the dependencies with `python -m pip install -r requirements.txt`. The interpreter must provide `hashlib.file_digest` and support assertions. Each command writes to a new directory outside the source tree. Allow at least 30 GB of working space for the full calculation. On Windows, use a short path.

### Restore the motion archives

The `histories` mode also evaluates `history_peaks.csv` from the complete motion histories. It compares all 521 section depths at every retained time step with static peaks from the compact inputs and checks the ratios in Figure S38. For the two static bounds and both recovered ratios, the denominator is the maximum equivalent head moment obtained from the common stiffness matrix. The dynamic ratio uses the maximum head moment in the dynamic model. The relative tolerance on these five quantities is 1e-8. Use `--workers 3` to split the event calculations across three processes.

The distribution on [GitHub](https://github.com/persistence2022/6-code-and-data) stores the two motion archives as [separate files](https://github.com/persistence2022/6-code-and-data/releases/tag/motion-histories). Run `python fetch_histories.py` from this directory to obtain both archives before using the histories, matched or full modes. These three modes check the size and digest of each archive before creating any outputs. The test, example, response, pilot, integration, bounds, trial, evidence and plots modes use the compact inputs directly. The script checks the SHA-256 digest of each part and of each assembled archive against `history_files.json`. It reuses verified downloads after an interruption. Allow 6 GB of free space during assembly. When both archives are already present, the command only checks their integrity. Leave the files compressed in `Histories`.

### Run the analysis

```text
python -B -X utf8 reproduce_article.py "../../Examples" --mode test
python -B -X utf8 reproduce_article.py "../../LocalResponse" --mode response --workers 3
python -B -X utf8 reproduce_article.py "../../Modes" --mode integration --workers 4
python -B -X utf8 reproduce_article.py "../../Bounds" --mode bounds
python -B -X utf8 reproduce_article.py "../../DepthExample" --mode trial --workers 2
python -B -X utf8 reproduce_article.py "../../LocalDemand" --mode evidence --workers 4 --emf
python -B -X utf8 reproduce_article.py "../../Motions" --mode histories
python -B -X utf8 reproduce_article.py "../../Plots" --mode plots --emf
python -B -X utf8 reproduce_article.py "../../Analysis" --mode full --workers 4 --emf --matlab
python -B -X utf8 reproduce_article.py "../../Pairs" --mode matched --analysis "../../Analysis" --emf
```

| Mode | Calculation | Outputs to inspect |
| --- | --- | --- |
| test | Section moment ranges, the modal table, depth comparisons, cross-study inputs, compact peak recovery, analytical checks and small examples | `moment_ranges.csv`, `Table1.csv`, `Depth_comparisons.csv`, `comparisons.csv`, `recovered`, `Tolerance/grid` and topic folders |
| example | Short structural and sensor comparisons, two interface records and both fits to the gauge maximum | `Response/results` |
| response | Static load ratios, paired inertia models, profile contrasts, gauge allocation, centrifuge peak locations, head motion errors and instrument floors | `Response/results` and `Response/art` |
| pilot | The alternative time integrator at three stations | `Response/results/integration` |
| integration | Full eigenbasis and complex recurrence for the paired inertia models | `Response/results/integration` |
| bounds | Sparse pile solutions, critical load ratios, polygon distances and a second reading coverage algorithm | `Response/results/boundary` |
| trial | Two motion records for the depth calculations, the end values of the coupling fraction, a short set of centrifuge fits and the paired demand calculation | `Decision/results` and example plots |
| evidence | All coupling levels, centrifuge fits, seismic contrasts, depth sampling, the head-motion baseline, instrument errors and calibration by station | `Decision/results` and `Decision/art` |
| histories | Static peak recovery from the full simulated pile head motions and extraction of the responses used to infer peak bending | `pile_series`, `pile`, `inference`, `Layers` and `history_peaks.csv` |
| plots | Reconstruction of the numerical artwork from the supplied results, including generation of plotting data | Figures in the topic folders and the comparison tables |
| full | Static calculations, single-axis and rotated responses, mesh and depth comparisons, the five numerical studies and comparisons with newly computed head histories | Topic folders, `DirectionalResponses`, `Depth_from_histories.csv`, `history_peaks.csv` and the article tables |
| matched | Depth contributions, all calibration intervals and continuous profile bounds from completed studies | `Layers`, `Direction`, `Responses` and `Tolerance` |

Omit `--emf` outside Windows. Omit `--matlab` to use the supplied comparison with the independent time integrator. Set the MATLAB executable as described below to regenerate that comparison. The complete analysis and the motion extraction address different questions. The full mode solves the structural equations and includes the integration, bounds and local demand calculations. The Decision module uses the supplied response tables, compact head motions and calibrated quantities to keep the comparisons on a common basis. The histories mode checks recovery from the archived trajectories. Each study uses local inputs. The driver compares shared quantities after the complete solution. The last command repeats the paired comparison using completed studies in Analysis. It checks the shared inputs, reconstructs the dynamic head histories from Mechanics and takes the condensed foundation histories from Pile_recovery.zip. The full run already includes this comparison.

### Reading the article results

| Directory | Article item | Instructions |
| --- | --- | --- |
| [Overview](Overview/Data%20and%20Code/README.md) | Figure 1 | Jacket geometry, records, moment profiles, sensor layouts and the reading domain |
| [Model](Model/Data%20and%20Code/README.md) | Figure 2 and Table 1 | Jacket geometry, support properties, modal results and section sampling |
| [Pile](Pile/Data%20and%20Code/README.md) | Figures 3 to 5 and Table 2 | Static recovery, convex hulls, moment bounds and signed measurements |
| [Direction](Direction/Data%20and%20Code/README.md) | Figures 6 to 8 and Table 3 | Exchange of head histories, changes in peak moment and rotation of the recorded pair |
| [Centrifuge](Centrifuge/Data%20and%20Code/README.md) | Figure 9 and Table 4 | Measurements and bending predictions at model scale |
| [Inference](Inference/Data%20and%20Code/README.md) | Figures 10 to 14 and Table 5 | Bounds on the two target piles, precision, target coverage and issued estimates |
| [Response](Response/README.md) | Figure 15, Figures S38 to S43 and Tables S27 to S30 | Static bending, bounds from head load envelopes, sensitivity to inertia, gauge allocation and joint performance |
| [Decision](Decision/README.md) | Figures S44 to S49 and Table S31 | Coupling, stress increments, moment gradients, gauge selection and calibration sensitivity |
| [Compatibility](Compatibility/Data%20and%20Code/README.md) | Figure 16 and Table 6 | Shared profiles, sensor combinations and continuous recovery |
| [Screening](Screening/Data%20and%20Code/README.md) | Figures 17 and 18 and Table 7 | Stress thresholds, station resampling and modal estimates |

The analysis in `comparisons.py` supports the Discussion. The article artwork package contains editable PowerPoint drawings for Figs. 1, 2, S10 and S18. The plotting programs generate the remaining 63 figures from the same numerical series in each export format. The adjacent `Tables` directory supplies the data for seven main tables and 31 supplementary tables. The programs use local copies in the study folders.

### Reflected member ends

Figures S7 and S21 distinguish a change in the reported end number from a change between distinct symmetry groups. The plotting programs read the joint coordinates and member connectivity. For each oriented end, they reflect both nodes in the vertical plane through pile 16 and the tower axis. A reflected end must have the same cross section and member type. The two ends of the same member remain distinct unless the reflection interchanges its nodes. Each group contains one end or a reflected pair. The rule applies to the single component comparisons in these panels. The gravity comparison uses horizontal excitation along Y.

The columns `mirror_only` and `group_change` in `critical_sets.csv` and `preload.csv` distinguish the two kinds of change. The column `switches` in `preload_counts.csv` counts all changes in the reported label. The plotted count `group_changes` excludes changes within a reflected pair. The calculation preserves the original member identifiers and the stress histories.

### Motion archives

* `Histories/Pile_recovery.zip` contains 100 condensed support histories for 25 earthquakes, two structural axes and two stiffness families. The three pile heads and 13 profiles per family give 3900 peak comparisons. The compact table records 307 governing states.
* `Histories/Inference.zip` contains the data for 512 response histories from 59 earthquakes. The extraction compares the arrays used in inference with the compact inputs. These cases share earthquakes with the static recovery calculations. The independent sampling unit is the earthquake.
* The signal on pile 16 and the larger target peak on piles 17 and 18 are separate maxima. At the common calibrated tolerance at 0.5 m section spacing the single sensor and the pair meet the precision criterion in 44 and 45 evaluation earthquakes. Target coverage holds in 41 and 20. The joint counts are 36 and 20. Each count uses all four generating depths and the same 50 evaluation earthquakes. At the specified error bounds the single gauge and the mandatory pair meet the 1% target throughout the four reading boxes in 38 and 20 of these 50 events. The optional projected estimate retains all 38 under the original calibration. These counts differ from the joint counts because the tests use different reading domains and target criteria. Section S9.12 uses the same events to assess sensor information, the absolute error floor and omission of a calibration station. Changes to inverse inputs leave the simulated observations and reference peaks fixed.

### Contributions by depth and robustness to measurement error

The full analysis produces the tables and plots below. To compute just these quantities from an existing set of complete numerical studies, run the following command. The directory after `--analysis` contains the Mechanics, Compatibility and Inference output folders. This command reads them without modifying them.

```text
python -B -X utf8 reproduce_article.py "../../Matched" --mode matched --analysis "../../Analysis" --emf
```

* `layer_moments.py` uses both bending planes of pile 16 and the section 6 m below the mudline. For each mesh and earthquake, the dynamic supports with second interfaces at 5 and 8 m supply two sets of head histories. For each history, the static 5 m and 8 m profiles act at a common time selected by one of their recovered peaks. The integration intervals end at 2, 5 and 6 m. Each integral contributes to the change in the resultant at the same section and instant. The denominator is the resultant for the 8 m profile. The three contributions and their sum are in percent. The integrals use 12 Gauss points per interval and are checked against eight points and the end forces.
* The reference results in `Direction/Data and Code/results` contain the corresponding `layer_cases.csv`, `layer_integrals.csv` and `layer_intervals.csv`. Figure 7 uses the primary mesh. For the fixed section, rows with `peak_profile_m` equal to 8 use the peak time from the 8 m profile. The search over the full pile allows both the time and the sampled depth of the maximum to vary with the profile. The depth search evaluates vertices of the convex hull of the four head motion components because the norm of the linear recovery map is convex. Condensed supports are indexed by K and have no pile mesh. Labels P5 and P8 in the trajectory column refer to the head motions from P80d5 and P80d8. The first four rows of each head history carry translation and rotation in each bending plane at pile 16. The moment arm always extends to the fixed depth of 6 m.
* `tolerance.py` compares sensors at 6 m and at 2.5 and 6 m. It reads the calibration limits from Inference and the continuous operator bounds from the matched Mechanics inputs. Tolerance is expressed in parts per million in `Tolerance/results/intervals.csv`. Include each left endpoint and exclude the right endpoint. The absolute floor equals the relative fraction times one tenth of the calibration scale. Rows of `branch_cases.csv` give the radius bounds in percent at zero error and at 477.475 parts per million. The latter value encloses the calibration interval from above. A lower bound at 477 parts per million checks decisions inside the interval. Empty precision entries denote cases that failed coverage. The joint indicators in `branch_events.csv` require success for all four generating depths. The two meshes repeat the same earthquakes.
* `at_setting.csv`, `groups.csv` and `omit_evaluation_station.csv` describe the selected tolerance. The difference in percentage points is the single-channel rate minus the two-channel rate. Each omission removes all evaluation earthquakes at one station without changing the sensor choices. The row labelled None keeps every station. The equally weighted station estimate averages the differences within stations.
* `tolerance_plot.py` draws Figure S37. The individual plotting tables are in `Tolerance/plot_data/FigS37`. The matched mode writes `Layers`, `Responses`, `Direction` and `Tolerance` below its destination. The event and station keys are preserved. `compare_pairs.py` compares keys, classifications and counts exactly and checks the remaining numerical entries with absolute and relative tolerances of 2e-8 and 2e-9 in the tabulated units.

## Numerical studies and source files

Keep the research folders together. The CSV tables preserve numerical inputs and derived values at their stored precision. The corresponding Word tables round values for display. The prefix S identifies supplementary figures and tables. For Table S6, multiply the gap in meganewton metres by 1000 to obtain kilonewton metres. Multiply the radius in percent by 10 000 to obtain parts per million. The percentage conversion also applies to the drift change in Table S22. Lower and upper bounds are rounded outwards after conversion. The event counts and threshold decisions use the stored values.

| Study | Supplementary sections | Figures | Tables | Basis of the calculation |
| --- | --- | --- | --- | --- |
| Mechanics | S1 to S4 | S1 to S9 | S1 to S8 | Archived vector plots, reference geometry, paired horizontal ground motions and elastic pile models |
| Centrifuge | S5 | S10 to S12 | S9 and S10 | Two monotonic model tests, surface kinematics and bending measurements |
| Inference | S6 | S13 to S17 | S11 to S15 | Simulated pile-head histories and moment envelopes for 59 earthquakes |
| Screening | S7 | S18 to S27 | S16 to S20 | Simultaneous stresses and displacement indicators in the jacket |
| Compatibility | S8 | S28 to S36 | S21 to S26 | Rotated responses, common head histories, interval enclosures and admissible measurements |
| Tolerance | S8.16 | S37 | | Error range, continuous radii and station weighting |
| Response | S5 and S9 | S38 to S43 | S27 to S30 | Peak location, load transfer, inertia, interface position, monitoring layout and errors in the prescribed motions |
| Decision | S9.1 and S9.7 to S9.12 | S44 to S49 | S31 | Matched loads, fitted moments, paired errors, subdivision in depth, constrained estimation and calibration sensitivity |

The calculations use 64-bit CPython on Windows. The main dependency list covers numerical analysis and plotting. Each study also has its own list. Use Times New Roman for figures and Windows GDI for EMF export. MATLAB is needed to repeat the separate calculations described below.

## Running the five numerical studies separately

Run these commands from the directory containing `study_all.py`. Use a short writable destination outside the extracted manuscript. The relative paths below place outputs beside the manuscript directory. Each requested study must have a new destination. The first command checks inputs and executes module tests and small examples. The second uses the supplied tables to reconstruct the figures. The third repeats the complete studies with four workers where the programs support this option.

```text
python -B -X utf8 study_all.py "../../ModuleExamples" --mode test
python -B -X utf8 study_all.py "../../Artwork" --mode plots --emf
python -B -X utf8 study_all.py "../../ModuleAnalysis" --mode full --workers 4 --emf
```

Omit `--emf` for numerical tables and PDF and SVG plots. The following command runs only the inference and compatibility studies.

```text
python -B -X utf8 study_all.py "../../Selected" --mode full --study Inference Compatibility --workers 4
```

The complete Mechanics calculation starts from the input files, runs for several hours and needs substantial temporary storage. Allow at least 30 GB for its outputs and scratch files. The reference machine has 64 GB of memory. Set `JACKET_WORKERS` to 1 to serialize the primary structural loop. The other studies can run separately from the supplied inputs. The `--workers` setting applies to Inference and Screening. The latter accepts up to eight workers.

To repeat the MATLAB checks as part of a fresh Mechanics calculation, make the MATLAB executable available as `matlab` or set the environment variable `MATLAB` to its full path. The following command includes the full Python solution.

```text
python -B -X utf8 study_all.py "../../IndependentSolver" --study Mechanics --mode full --matlab --emf
```

Without `--matlab`, Fig. S5(d) uses the supplied solver comparison. The optional calculation repeats the static and archive checks and computes nine time histories from common assembled matrices using a separate eigenvalue solver and a real state transition matrix. The test checks the time integrator and response recovery on those matrices.

## Read the outputs

* In the output for Mechanics, `Data and Code/production/results/main` holds the primary results, `Data and Code/results` contains the other analyses, `Data and Code/table_data` holds the tabulations and `Figures` contains the plots.
* Centrifuge and Inference write the numerical results in `analysis` and the supplied article and supplementary artwork in `art`. The collocation solutions for the centrifuge profiles are in `collocation.csv`.
* Screening writes its analyses under `analysis/results` and prepares plots and tables under `analysis/generated`. Compatibility writes the numerical comparisons under `analysis/results`, the tables under `analysis/Tables` and the plots under `analysis/artwork`. In plots mode these four studies each use `art`.
* Figures S10 and S18 are editable PowerPoint diagrams. Their slide files are in the artwork package under `Figures/Supplementary_Information/Sources`. The analysis programs reconstruct the quantitative plots. The PowerPoint drawings retain the instrument positions, member geometry and annotations separately.
* The Sources folders in the main and supplementary artwork directories preserve the plotting programs. Executable copies are placed next to the data in each study. The `plot_data` folders contain the numerical series used for the artwork.

## Data sources and processing

* The New Zealand GeoNet programme provides the [earthquake catalogue](https://doi.org/10.21420/0S8P-TZ38) and [strong motion products](https://doi.org/10.21420/X0MD-MV58) cited under GNS Science. The programme sponsors are NHC, Earth Sciences NZ, LINZ, NEMA and MBIE. The [GeoNet data policy](https://www.geonet.org.nz/policy) identifies Earth Sciences New Zealand as the copyright holder for GeoNet content and links to [CC BY 3.0 New Zealand](https://creativecommons.org/licenses/by/3.0/nz/). The analysis selects paired horizontal records, converts accelerations to SI units and uses the channel azimuths to define the orientation of the second component. Rotated and scaled inputs and all structural responses are calculated quantities.
* The [reference jacket and turbine files](Mechanics/Data%20and%20Code/input/reference/README.md) supply geometry, inertial properties and elastic support data. The source tables and [upstream licence](Mechanics/Data%20and%20Code/input/reference/LICENSE.txt) accompany the extracted inputs. The layered profiles reproduce prescribed static head matrices.
* The [centrifuge input descriptions](Centrifuge/Data%20and%20Code/README.md) identify the two monotonic tests from the MIDAS archive of Huan Wang, Amin Askarinejad and Federico Pisanò. The archive is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The input files retain the measured values in model units. Interpolation to a common force, fitted profiles and model responses enter the comparison separately.

## Shared inputs and independent units

A ground-motion identifier denotes one earthquake. The nine calibration and 50 evaluation earthquakes retain their original roles across studies. The two horizontal components, rotations, supports, interfaces, meshes and sensor configurations share their earthquake. The 11,009 ordinates from the archived drift plots have no equivalent event pairing. They enter the classification analysis as plotted responses. M1 and M2 in the centrifuge study are separate physical tests with repeated loading and depth measurements. Pile readings in Inference and Compatibility are simulated.

Each topic uses its own local input tree. A full numerical run evaluates the five topics in succession from these inputs. The Inference and Compatibility studies share the same retained histories, geometry and soil profiles. The Compatibility calculations also start from the indicated directional response and interval tables. Rebuilding the histories and interval enclosures is part of Mechanics. The optional data checks described in the study guides connect these calculations. Changing the model or the record selection requires regenerating those inputs before using the downstream studies.

### Check shared inputs

The following commands start in the directory containing `study_all.py`. The first checks the retained event metadata, motion files, reference geometry, soil parameters and the shared records used by Inference and Compatibility. It compares the 769 sets of soil moduli with the unrounded profile table. The second also checks 52 response and interval inputs and two tables of depth bounds against the output of a complete Mechanics run. For compressed CSV files it compares the uncompressed contents. These equality tests detect changes in the supplied data or in recalculated files. They assume the same numerical libraries and output formatting. Use the extraction command in the Inference guide to compare the 59 sets of retained responses with the full histories.

```text
python -B -X utf8 compare_studies.py
python -B -X utf8 compare_studies.py --mechanics "../../ModuleAnalysis/Mechanics/Data and Code"
```

See [Mechanics](Mechanics/README.md), [Centrifuge](Centrifuge/Data%20and%20Code/README.md), [Inference](Inference/Data%20and%20Code/README.md), [Screening](Screening/Data%20and%20Code/README.md) and [Compatibility](Compatibility/Data%20and%20Code/README.md) for individual commands, units, data types and numerical criteria.


## Editable artwork in the full article package

The numerical analyses run from Data and Code. The separate artwork directory in the full package contains the grouped PowerPoint slides, figure data and drawing programs. The manuscript and supplementary figures are organized by figure number within PDF, SVG, EMF and Sources. The two summary drawings also have complete drawing programs. These drawing programs use the accompanying Figures directory. The numerical plots use the code and inputs in Data and Code. For these programs use Windows, desktop Microsoft PowerPoint, Times New Roman and Cambria Math. Install the artwork dependencies from a PowerShell prompt in Data and Code. Give each command a new output directory and retain the relative positions of the manuscript, data, tables and artwork folders.

~~~powershell
python -m pip install python-pptx pywin32 lxml Pillow numpy PyMuPDF XlsxWriter
python -B -X utf8 ../Figures/Figure_1_Methodology_final/Sources/draw.py ../../Method_diagram
python -B -X utf8 ../Figures/graphical_abstract_final/Sources/draw.py ../../Visual_summary
~~~

Each command builds an editable drawing from the article data and exports a single slide as PDF and EMF. The SVG contains vector outlines from the PDF. The embedded chart workbooks in the graphical abstract are also available separately under Source_Data. The software used for the quantitative models and plots is specified in the numerical requirements file.
