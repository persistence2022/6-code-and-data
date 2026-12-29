# Peak bending in uninstrumented piles

The calculations condition on simulated pile head motions. A simulated reading of peak bending on pile 16 restricts a set of statically equivalent soil profiles. The prediction concerns the largest simultaneous resultant bending moment taken over time, section and piles 17 and 18. The dynamic reference moments enter model calibration for the nine calibration events and scoring for evaluation cases. The rule for issuing a prediction uses the surviving model intervals.

## Run the analysis

Extract the complete study folder. Keep the Figures and Data and Code folders side by side under the study folder. Open a shell in `Data and Code/Inference/Data and Code`. Use Python 3.12.16 with the packages in requirements.txt. Numerical analysis uses NumPy, SciPy and pandas. Matplotlib and Times New Roman are required for the figures. Windows GDI, PDFium and Pillow support vector EMF production. Supply new output paths outside the study folder.

```text
python -B analyse.py --test
python -B analyse.py --example --workers 4 --output "../../../../Inference_example"
python -B analyse.py --workers 4 --output "../../../../Inference_analysis"
python -B rebuild.py "../../../../Inference_artwork" --from-analysis "../../../../Inference_analysis" --emf
```

The first command tests interval endpoints, partitions, competing targets and stiffness recovery. The example uses the nine calibration events plus three evaluation events. Only the complete analysis supplies the figures and tables. The last command writes 10 figures, their 39 source tables and 6 numerical tables. Omit the EMF switch for PDF and SVG output alone. Omitting the analysis path reads the supplied results. The rebuild destination must be empty. The example and analysis destinations are separate from each other and from the artwork destination.

The worker count sets the number of processes used to recover the static response. Each process uses one numerical thread. Keep assertions enabled. Model evaluation is deterministic. The two numerical test modules each use the fixed seed 20261222. Repeated runs read the specified inputs and recompute the arrays. No external data service is required.

## Input arrays and physical units

- The file input/earthquakes.csv uses one string identifier per earthquake. The group `development` contains 9 calibration earthquakes. The evaluation sets contain 16 original events in `evaluation`, 15 additional dates in `dates` and 19 additional stations in `new`. The columns n, dt_s and component describe the sampled input. The first horizontal component acts along the jacket Y axis. The response continues through a return to zero acceleration and free vibration.
- The file input/mechanics.json contains the pile length in m, the bending rigidity in MN m², the shear rigidity in MN and the head stiffness mapping translation and rotation to shear and moment. Matrix entry units in row order are MN/m, MN, MN and MN m, with angles in rad. Depth is positive downward from the mudline. The first layer boundary lies at 2 m.
- The file input/layers.csv gives 769 second boundary depths from 5 to 8 m and three soil moduli in MN/m². The interval is 1/256 m. Taking every 64th row from the first yields 13 profiles. Taking every 256th yields four. All profiles have the same static pile head stiffness.
- Each file in input/peaks is one earthquake. Load with numpy.load and allow_pickle=False. K80 uses the condensed stiffness and occurs for 40 events. P50 and P25 denote the two pile element lengths of 0.5 and 0.25 m. A suffix from 5 through 8 gives the generating interface depth in m. Each of 59 events has eight inertial histories. Earthquake, mesh, interface and layout jointly index scenarios. Repeated scenarios share their earthquake.
- For each motion prefix, the arrays ending in _head_16, _head_17 and _head_18 store the retained columns of the two bending planes in the order horizontal x displacement, negative global y rotation, horizontal y displacement and global x rotation. Units are m and rad. The corresponding _index arrays give zero-based sample indices. The _head_length scalar gives the full length. Inertial _moment arrays give the maximum over time of the instantaneous resultant in MN m for each pile and section. Rows follow piles 16 through 18. Columns start at the mudline and extend through 65 m at the mesh spacing.
- K80 target sections are 0.125 m apart. K80 signals are sampled at 41 depths at intervals of 0.5 m down to 20 m. Inertial comparisons use common 0.5 m sections, including on the finer mesh. The depth ordering diagnostic also uses the native 0.25 m sections. A reported moment in kN m is 1000 times its internal value.

## Full time series

The supplied peak-support arrays suffice for all calculations above. After extracting the histories with the archive command below, the optional command accepts full twelve-row head histories and inertial moment envelopes in a separate histories folder beside the manuscript folder. The Mechanics calculation generates the underlying histories.

```text
python -B support.py "../../../../FromArchive/histories" "../../../../Inference_retained"
```

Each full _head array contains consecutive four-row blocks for piles 16 through 18. The peak search uses the same two-component operator in both planes. In normalized coordinates its squared resultant at a fixed time is an affine function of the cosine and sine of twice the operator angle, multiplied by the squared operator norm. The angular search divides one period into 128 sectors. The amplitude of the two varying terms bounds the angular derivative. A sample survives if its upper bound reaches the largest lower bound in any sector. The saved columns retain the original coordinates. This reduction preserves the peaks required here. The complete histories support other time-dependent analyses.

## Recover the retained arrays from complete motions

To reproduce the retained sample selection, pass either the accompanying archive of complete motions or the directory produced by a full Mechanics calculation to `extract_histories.py`. The following commands assume that the archive and the output folder named Analysis are beside the extracted manuscript directory. Choose one source. Run from the Inference directory named Data and Code.

```text
python -B -X utf8 extract_histories.py "../../Histories/Inference.zip" "../../../../FromArchive"
python -B -X utf8 extract_histories.py "../../../../Analysis/Mechanics/Data and Code" "../../../../FromMechanics"
```

The routine checks the 59 event identifiers and 512 response histories. It writes complete motions to `histories`, reduced arrays to `peaks` and per-event differences to `comparison.csv` inside the chosen output folder. The head coordinates, time indices and moment envelopes are compared with the supplied input arrays. The 59 retained archives are shared with the Compatibility study. The optional full histories are unnecessary for calculations that start from these retained arrays.

## Results

All tables under results retain numerical precision for further calculations. Values with a pct suffix and the columns before, after and relative_halfwidth are percentages. Differences between percentages are in percentage points. The margin and bias fields are fractions. A positive infinite coverage threshold indicates a missing side. A nonpositive precision threshold precludes every nonnegative setting. A blank error or estimate accompanies a case with no issued prediction. Width reduction is defined only for cases with solutions over the complete reading domain.

| Files | Interpretation |
| --- | --- |
| condensed, at_six_metres, resolution | K80 responses, radii and extremal profile pairs. The suffix in signal_z00 through signal_z40 equals twice the depth in m. |
| critical_floor, calibration_path | First conflicts at a fixed relative error and lower bounds from continuous paths between endpoint signals. |
| library, allowances, central_reading | Static candidates driven by inertial histories, calibrated model error bounds and central readings. |
| fixed_floor, separate_errors, single_bounds | Coverage with one depth, allowance comparisons and single-channel precision thresholds. The columns covers_all, one_candidate, fixed_candidate and covers_profile refer to the hull, a supporting candidate at each reading, one candidate throughout and the generating candidate throughout. |
| depth_change, fixed_motion | Changes in maxima and peak locations with all piles or only the uninstrumented piles. The fixed motion calculation applies every candidate operator to each prescribed history. |
| calibration, selection, common_tolerance | Precision thresholds per calibration case, layout rankings and the common setting. Selection shows the half threshold for each winning layout. The comparison uses the same setting from common_tolerance for every layout. |
| layouts, layout_events | Coverage and precision for four single depths and six pairs. An event requires success at all four interfaces. |
| issued, events, changes | Decisions on open reading cells, edges and vertices, followed by event scores and paired transitions. |

In changes.csv, select level event, mesh_m 0.5 and cohort all. The single column uses 6 m and the pair uses 2.5 and 6 m. Of the 50 evaluation events, the precision counts are 44 and 45. Coverage gives 41 and 20. The intersection gives 36 and 20. Output within 1% at every admissible reading gives 38 and 20. The separate_stations cohort excludes the evaluation earthquake at the station shared with calibration.

The computed decision uses the unrounded tolerance and a floor equal to that tolerance times one tenth of the calibration median. The closed coverage endpoint and open precision endpoint require full precision. Compare integer decisions exactly. For checks on numerical responses use absolute tolerance 2 × 10⁻¹⁰ in MN m and relative tolerance 10⁻¹⁰. Keep the original scale for small responses. The tables in Tables retain full precision. The Word tables use display precision.
