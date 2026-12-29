# Static pile-head equivalence and local bending moments

## Reproducing the calculations

Keep `Data and Code`, `Figures` and `Tables` together under `Pile`. Run the following commands from `Data and Code/Pile/Data and Code` in a Python environment with the packages listed in `requirements.txt`. The numerical implementation uses Python 3.12.16 in 64-bit Windows. The plots use Times New Roman and STIX mathematical glyphs. The EMF exporter requires PDFium and Windows GDI. Leave Python assertions enabled.

```text
python -B rebuild.py all --emf --output "../../../../pile_calculation"
```

Choose a new or empty output directory for each calculation. The program copies the inputs and code, recomputes the static fields, bounds and table, draws the figures and tests the results. Omit `--emf` for PDF and SVG alone. With no output argument the program reports the temporary directory it creates. Alternative commands for smaller tasks follow.

```text
python -B rebuild.py figures --emf --output "../../../../pile_artwork"
python -B rebuild.py mechanics --output "../../../../pile_mechanics"
```

The `figures` action reads the supplied results to draw all three figures and regenerate the numerical source for Table 2. The `mechanics` action solves the static cases and constructs the hulls and peak intervals. The `all` action also evaluates continuation, the signs of the modulus derivatives, the two-section search, the alternative static formulation and the response peaks from the governing states.

## Inputs and units

- The beam model uses metres, meganewtons and radians. Soil stiffness has units of MN per square metre. The bending and shear rigidities have units of MN m² and MN. Table 2 reports rotations in milliradians.
- `input/reference` contains the structural properties and head stiffness. The reference files retain their accompanying licence. The seed profiles in `input/seeds` initialize the stiffness match. The continuation nodes supply trial values for enclosing the high-coupling branch.
- Family codes 75 and 80 identify coupling multipliers of 0.75 and 0.80. The depth of the second interface ranges from 5 to 8 m at 0.25 m spacing. The first interface is at 2 m. The 521 reporting depths run from 0 to 65 m at 0.125 m spacing. The interval routines and figure definitions use these grids.
- `config.json` sets the static output steps, the two-thread limit for numerical libraries and the seed 20261222 for the randomized geometry tests. The physical comparisons use fixed profiles and histories.
- A unit vector in the transformed head coordinates represents a work product of 1 MN m. This quantity equals twice the strain energy. The maximum section gap, the maximum gap between peak magnitudes and the maximum relative radius can occur at different head directions.

## Time histories for Fig. 5(d)

The full time series are simulated pile-head displacements and rotations. The event set contains 25 earthquakes. Each first component acts separately along the two axes. Each case is evaluated in both condensed models, with heads at joints 16, 17 and 18. Comparisons within a family share the head histories.

The compact inputs in `input/governing_samples.csv` contain the union of the 307 states that govern the 3,900 peak recoveries. The columns identify the family, event, excitation axis, joint, zero-based sample index and the translation and rotation in each local bending plane. The table `input/event_peaks.csv` supplies the comparison peaks for the three heads and 13 profiles. The script `recover_peaks.py` evaluates both bending components and their resultant. A run on the retained states reproduces the recorded extrema. Searching for the extrema over time requires the complete histories.

From this module, the following command extracts the 100 cases from `../../Histories/Pile_recovery.zip`, recovers every peak and then processes the separate archive used for inference. Select an unused destination.

```text
python -B -X utf8 ../../reproduce_article.py "../../../../pile_histories" --mode histories
```

The 100 NPZ files are named `K{family}_{axis}_{event}.npz`. Each file contains `dt_s` of 0.005 s and the full `head` array. Its 12 rows form three blocks of four in joint order. Each block contains the first translation, first rotation, second translation and second rotation. The maximum row norm of the transformed recovery matrix times the Frobenius norm of the transformed motions bounds all section resultants at one sample. The search omits a sample only when its bound is below an attained value. The output records the governing index, depth, peak and comparisons for each family. These calculations start from the computed histories.

## Output guide

| File or directory | Interpretation |
|---|---|
| `production/results/main` | Static fields, moment recovery, work integrals, directional comparisons and section bounds from `src/pile.py`. In `energy_pairs.csv` the column `peak_gap_MNm` is the maximum over common sections of the absolute signed difference. |
| `results/geometry/all` | `bounds.csv` separates the section bound `section_MNm`, the peak gap `peak_MNm` and the relative radius `radius_pct`. The columns containing `181` use a one-degree angular sample. The `assembly` rows of `histories.csv` use the resultant over all three piles. |
| `results/geometry/all/peak_sections.csv` | Supporting sections at the maximum grid peak gap in Fig. 5. The single index in `witness.csv` and `attainment.csv` represents one maximizer. The support test in `peak_sections.py` resolves the tied sections at 6.625 and 6.750 m by the normal to their common edge. Use the edge normal at full precision. The rounded angle can separate the two ordinates. |
| `results/certificate/all` | Ordered root enclosures and separate bounds for section grids and continuous depth. Floating-point solutions in the response tables approximate the enclosed roots. For comparisons beyond displayed precision use the interval bounds. |
| `results/continuation/all` and `results/compensation/all` | Contraction estimates over adjacent interface intervals, containment at joins and derivative bounds for each layer. |
| `results/section_check/all` | Relative and absolute guarantees across the set of profile pairs and all normalized head directions. The two depths are chosen before the direction is known. The error boxes refer to a known motion and signed readings. |
| `plot_data/Fig3`, `plot_data/Fig4` and `plot_data/Fig5` | Inputs to the individual panels. The native plotting programs are in `../Figures/Sources`. The figures retain vector curves, markers and labels. |
| `../Tables/Table2.csv` | Unrounded response columns written by `make_table.py`. The two head motions attain the section bounds. The last two columns use their own maximizing directions. |

For a separate numerical check, run `python -B check_mechanics.py`. This calculation assembles all nodal equations with both end conditions. It uses a scaled matrix series and nine-point Gauss integration in each span. It checks the work and section moment identities, the 156 within-family comparisons and the displayed precision of Table 2. The absolute tolerance for its table comparison is 1e-8 in each column's units. It also requires agreement after rounding at the precision used in the paper.
