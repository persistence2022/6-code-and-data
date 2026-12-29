# Moment recovery in monopile centrifuge tests

## Running the analysis

Use CPython 3.12.16 with the dependencies in `requirements.txt`. Numerical calculations use NumPy, SciPy and pandas. The figure programs require Matplotlib and Times New Roman. Windows GDI, Pillow and PDFium provide the EMF export and the independent image comparison. Keep the sibling folders `Figures/Sources`, `Tables` and `Data and Code` together. The calculations read local inputs. An internet connection and a separate data download are unnecessary.

Start in `Data and Code/Centrifuge/Data and Code`. Choose different, new output directories outside the distributed material. Keep Python assertions enabled. The examples use sibling directories above the manuscript folder.

```text
python -B analyse.py test
python -B analyse.py example ../../../../Centrifuge_example
python -B analyse.py complete ../../../../Centrifuge_computed
python -B compare.py ../../../../Centrifuge_computed
python -B collocation.py ../../../../Centrifuge_collocation.csv
python -B rebuild.py ../../../../Centrifuge_art --from-analysis ../../../../Centrifuge_computed --emf
```

The test checks a synthetic inverse problem, uniform layers, equilibrium and 400 symmetric matrix perturbations. The matrix check uses seed 20261222. All observation and fit calculations are deterministic. The example runs the 2% case with both force definitions on the initial search grids. The complete command runs all levels, both refined searches, alternative motion definitions and the conditional peak calculation. It uses one numerical library thread per process. Output is written via temporary files in the designated directory. A fresh destination prevents reuse of results from a different analysis.

The comparison uses the distributed CSV files under `results` as references, matching fields and rows with relative tolerance 1e-9 and absolute tolerance 1e-10. The complete run also writes intermediate search tables. Collocation checks the distributed values by a separate boundary value discretization with polynomial orders 10, 14 and 18. Its acceptance bounds are 1e-8 N m for the moments and the last refinement difference and 1e-8 for relative head motion.

To redraw from the distributed results, run `python -B rebuild.py ../../../../Centrifuge_figures`. Add `--emf` on Windows for EMF files. The destination contains vector artwork under `Figures`, the plotting coordinates under `Data and Code/plot_data`, the table data under `Tables` and separate diagnostics. The source files are `Figures/Sources/centrifuge.py` and `Figures/Sources/artwork.py`. The artist reads the analysis results directly. Retain the numerical precision of the CSV files.

## Records and scale

Huan Wang, Amin Askarinejad and Federico Pisanò deposited the [MIDAS centrifuge dataset](https://doi.org/10.4121/d04edde3-c05d-4818-9f64-bf1a2f3f86a6.v1) with 4TU.ResearchData in 2026 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Their [data article](https://doi.org/10.1016/j.dib.2026.113400) describes the apparatus, test sequence and data processing. The two monotonic files in `input` are unmodified. The manifest lists the 23 tests in the original archive and the reason for including or excluding each record. The 21 cyclic tests follow different loading protocols. The program verifies the SHA-256 digests of the two input files before calculation.

Use the model scale throughout. M1 has 404 steps and M2 has 413. The measured histories, reported surface quantities and strain-derived moments form two repeated loading paths. Heights are positive upwards. Depth is positive downwards. The source histories use kN, m and degrees. Convert force to N and angle to radians. The model uses m, N and N m internally. The station files report depth in mm. The model takes the 14 buried stations in increasing order, from 6 to 84 mm, and excludes the two nonburied sections from the peak and profile calculations.

The seven levels are 0.5, 1, 2, 4, 6, 8 and 10 percent of the outside diameter. At the first ascending crossing of each target in M1, interpolate every channel linearly between the same adjacent samples. In M2 interpolate at the first ascending crossing of the corresponding force. The M2 surface displacement can differ from that of M1. The sensor reconstruction alternative also recomputes the displacement used for the crossing.

## Mechanical definitions

The annular section has outer diameter 18 mm, wall thickness 1 mm, embedment 90 mm and load arm 90 mm. The flexural rigidity is the product of the supplied Young modulus and the second moment of area. The shear rigidity is the product of shear modulus, annular area and the correction factor in `Pile.__init__`. In the following expression, r is the squared ratio of the inner and outer diameters and nu is the Poisson ratio inferred from the two elastic moduli.

```text
kappa = 6 (1 + nu)^2 / [7 + 14 nu + 8 nu^2 + 4 r (5 + 10 nu + 4 nu^2) / (1 + r)^2]
```

The surface has internal shear −F and internal moment Fh. At the free toe both vanish. For the supplied slope phi with height, the section rotation with depth is F/S − phi. The reported surface moment equals the strain-derived force times the load arm. For heights y above the surface, the reported readings obey the linear relation used in Section 5.1 with the strain-derived force in the bending term. The primary comparison holds the reported displacement and slope fixed and uses each selected force for the shear correction and load matching. In `fits.csv`, the angle columns use the positive-up height convention in degrees. Negate these values in radians to obtain the model rotation. The field `GA_N` stores the effective shear rigidity including the correction factor.

A state consists of lateral displacement, section rotation, internal shear and bending moment. The scales are F times the cube of embedment divided by flexural rigidity, F times its square divided by flexural rigidity, F and F times embedment, respectively. `monopile.py` propagates the state by layer matrix exponentials. It evaluates the fitted fields by direct element assembly and initial value integration as additional numerical checks. The three scaled moduli equal the amplitude times normalized mid-depth raised to the common exponent. The amplitude lies between 0.001 and 100000 and the exponent between 0 and 4. The three starting log amplitudes are 0, 4 and 8, crossed with starting exponents 0.2, 1 and 3 for the layered fit. Uniform fits have zero exponent. The objective is the sum of squared relative errors in M1 translation and section rotation. `m1_objective` stores its square root.

The `load` calculation applies the matched shear and moment. The `kinematic` calculation prescribes the M2 displacement and section rotation without refitting the moduli. The peak is the maximum absolute moment at the same stations in each profile. The signed peak error is 100 times the ratio of the prediction to the M2 peak minus 100. The profile error in percent is 100 times the root mean square of the signed differences divided by the M2 peak. The repeat difference substitutes M1 for the prediction. Peak depth refers to the discrete station of the maximum.

## Search sets

The first interface stays at one third of the embedment. Matching the full dimensionless head matrix varies the second interface over the closed interval from 0.40 to 0.90 of embedment. Include two thirds explicitly. Matching one response also admits equal-thickness profiles for the rank-one matrix family in Eq. (21). In `path/search.csv` the field `eta` is the perturbation denoted by xi in the paper. Take both signs of logarithmically spaced magnitudes between 1e-6 and 1 and exclude −1. Log moduli for the continuation solves lie between −18 and 18. The acceptance threshold is 1e-7 for the maximum scaled matrix residual and, for the additional profiles, the maximum relative motion residual. Retain positive, nondecreasing moduli.

| Folder | Interface positions | Nonzero perturbations | Levels |
| --- | ---: | ---: | --- |
| `solve/section` | 52 | 97 | All seven |
| `refine/section` | 102 | 193 | All seven |
| `dense/section` | 402 | 769 | 6% |

Counts refer to admissible parameter settings. The uniform limit can give the same field at distinct interface positions. At 6% the two additional equality solves impose equal moduli in the upper pair or the lower pair while retaining the fitted response. The final finite set combines the dense fixed-matrix candidates, the admissible equal-thickness perturbations and these two solutions. At every other level use the intermediate grids. The peak span in percent is 100 times the difference between the largest and smallest sampled peaks divided by the smallest peak.

## Reading the files

- `results/interpretation/readings.csv` contains the check of the two transducers at each step. `solve/section/sampling.csv` records crossing indices. `LoadCell` denotes the transducer force and `SG` the strain-derived force.
- `interpretation/conditions.csv` and `stations.csv` compare the grids and motion definitions before the equality solutions. The `slope` alternative takes the negative reported slope as section rotation. The `sensors` alternative reconstructs displacement and slope with the selected force before correcting rotation. The `common` alternative uses the strain-derived force for the rotation correction while retaining load cell force for matching.
- `interpretation/resolved_ranges.csv`, `order_equalities.csv` and `station_intervals.csv` give the final 6% results. The nearest point in each station interval minus the M2 moment gives the signed gap. Its normalized root mean square is a lower bound for individual profiles because each station can choose a different value.
- `interpretation/peak_constraints.csv` and `constrained_profiles.csv` describe a separate reconstruction that uses the M2 peak magnitude as an extra equation. This calculation tests the information in a specified peak separately from prediction. `interval_shear.csv` uses the negative of each successive moment difference divided by station spacing in metres. The model value is also integrated by ten-point Gauss quadrature within each interval.
- `Table4.csv`, `TableS9.csv` and `TableS10.csv` under `interpretation` contain the source numbers for the editable tables. Figure 9 uses the matched profiles and the two distinct conditional calculations. Figure S11 compares calibration, transfer and prescribed motion. Figure S12 compares sampled ranges and station coverage. The subfolders under `plot_data` give the exact plotting inputs.
