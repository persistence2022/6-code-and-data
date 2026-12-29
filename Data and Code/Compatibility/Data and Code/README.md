# Measurement compatibility and the choice of sensor depths

This analysis asks which simulated readings a family of soil profiles can explain. Peak moments at four depths on pile 16 constrain the profile. The target is the largest resultant bending moment over the common sections of piles 17 and 18 and over sampled time. The final sensor selection problem tests signal agreement alone.

## Run from this directory

Start in `Data and Code/Compatibility/Data and Code`. Keep the sibling Figures directory in place. The reference environment uses 64-bit Python 3.12.16 on Windows and the numerical and graphics packages in requirements.txt. Use a standard interpreter with assertions enabled. Windows GDI and Times New Roman are used for EMF export. The figures use Times New Roman. Each command that produces files expects a separate empty or new output directory outside the study folder.

```text
python -B study.py --test
python -B study.py --example --output "../../../../Compatibility_Example"
python -B study.py --output "../../../../Compatibility_Analysis" --emf
```

The first command tests mechanical boundary conditions, simultaneous components, endpoints, interval contacts and pair selection. The example uses the NCHS evaluation earthquake at four generating interfaces on two meshes. Calibration retains all nine development events. The full command produces numerical results in results, Table 7 and Tables S21 to S26 in Tables, and vector artwork under artwork. Use --figures in place of --emf for PDF and SVG. With neither option the full command writes numerical files and tables only.

```text
python -B rebuild.py "../../../../Compatibility_Artwork" --emf
```

This last command rebuilds just the ten figures with their forty plotting datasets and the six supplementary tables. Table 7 comes from the full selection calculation. Figure programs are in the sibling Figures/Sources directory. Graphics files use a common physical width of 180 mm. Layout and EMF comparisons remain in the requested output directory. No network services or precomputed output directory are required. The single numerical thread setting precedes the NumPy import. The randomized interval test uses seed 20261223. All study cases use deterministic inputs.

## Cases and units

- Keep event identifiers as strings. One case is keyed by earthquake, mesh size and generating interface. The 50 evaluation earthquakes at 45 stations include 16 original evaluation records, 15 additional dates and 19 additional stations. Their labels are evaluation, dates and new. The four interface depths of 5, 6, 7 and 8 m, the two meshes and the measurement layouts reuse each earthquake. Passing an event requires passing at all four interfaces. The two meshes are reported separately.
- The calibration sample has nine other earthquakes from seven stations. Calibration uses the outer two generating interfaces and the 0.5 m mesh. The station omission calculation removes all calibration records of one station before refitting. It scores the same evaluation earthquakes at each fit. The discrete library contains 769 candidate depths from 5 through 8 m at a spacing of 1/256 m. Section comparisons use 131 depths at 0.5 m spacing on each pile, including for the 0.25 m mesh.
- Depth increases downward from the mudline. The first interface lies at 2 m. The pile length is 65 m. Stiffness properties in input/mechanics/mechanics.json use MN, m and rad. The flexural rigidity is in MN m² and the shear rigidity in MN. The entries of the two by two head stiffness have units MN/m, MN, MN and MN m in row order. The three distributed spring moduli in layers.csv are in MN/m². Candidate profiles match the same static pile head stiffness.
- Numerical moments are in MN m unless a field specifies other units. Multiply by 1000 to obtain kN m and by 1000000 to obtain N m. A fractional error of 0.01 means 1%. A relative tolerance of one part per million is 0.000001. The relative setting is half the limiting calibration value for the selected single depth. The floor is the relative setting multiplied by one tenth of the median calibration reference. The reference is the largest model signal at 6 m on the 13 equally spaced candidate profiles from 5 to 8 m. The reference scale, the relative setting and their product are computed before rounding.
- Pair masks use bit weights 1, 2, 4, 8, 16 and 32 in the order (2.5, 6), (2.5, 19.5), (2.5, 20), (6, 19.5), (6, 20) and (19.5, 20) m. Four-letter corner codes follow the order 2.5, 6, 19.5 and 20 m. L and H refer to the low and high endpoints of the reading range. Two-letter codes use the order of the selected pair.

## Physical and interval inputs

Each archive in input/mechanics/peaks belongs to one earthquake. Load the NPZ arrays with allow_pickle=False. The P50 and P25 prefixes represent pile elements of length 0.5 and 0.25 m. The next integer gives the generating interface depth. The moment array contains inertial peak resultants at native sections on piles 16 through 18. Each head block retains the simultaneous translation along x, negative rotation about y, translation along y and rotation about x. The two translations are in metres and the rotations in radians. Indices of retained samples are zero based. The angular envelope of the two bending components selects the time columns required for peak recovery. The time step and input component appear in earthquakes.csv. Excitation acts along the structural Y axis.

The recovery calculation uses the retained simulated head motions and a free pile toe. It solves the interface continuity equations for two independent unit head motions. At grid depths it uses the tabulated soil moduli. For a candidate between grid nodes the solver adjusts the three positive moduli until the condensed head stiffness matches the reference. The vector norm is taken at each common time before maximizing over time. The analysis compares four signals and the target against the reference libraries in input/joint and input/interior_test. It also evaluates the points used for coverage, pair selection and conflicting estimates.

The bounds in input/paired_sensors are numerical inputs from the continuous profile calculation. The files envelope/tiles.csv.gz and selection_bound/signals.csv.gz enclose the recovery over subintervals. A tick denotes 1/16777216 m measured from 5 m. Moments in integer bound fields use units of 1/18446744073709551616 MN m. Individual point enclosures, lower bounds for the target, contact information and bounds for switching pairs supplement these interval data. The programs recompute coverage and precision from the supplied bounds. They check interval partitions, signed gaps and the contact inequalities. They also check decisions against the archived classifications. The chapter calculations begin with the simulated responses and the interval enclosures. Regenerating the underlying dynamic histories and constructing the initial enclosures are separate upstream calculations.

The files in input/sectors, input/frame_time, input/bands and input/turning provide the angular, modal and section comparisons in Figs. S28 and S29 and Tables S21 and S22. Tables S23 to S26 and the other figures use the finite library, interval and response summaries in input/paired_sensors. The plotting data retain the case keys and the quantities actually displayed. The CSV tables keep the source numerical values. Lower bounds reported at finite precision are rounded toward smaller values.

## Reading the results

| Output under results | Interpretation |
| --- | --- |
| residuals.csv and recovery.csv | Maximum grid discrepancies per case and pointwise bending solutions. Slack is the smallest allowance remaining for the indicated constraints when tested. |
| grid.csv and diagnostics.csv | Three finite layouts and the effect of changing only the signal allowance, only the target allowance or both. |
| calibration.csv and station_cases.csv | Complete fits, station omissions and layout comparisons at the two fitted settings. |
| continuous.csv and conflicts.csv | Decisions for one depth and one pair on both meshes. A contact with a strictly positive gap separates the sets of estimates meeting the error criterion. |
| layout_comparison.csv and event_comparison.csv | Matched changes per case and after requiring all four generating depths. |
| excluded_widths.csv and switches.csv | Inward exclusion widths in percent of the half-width and overlap of two ranges at 19.5 m in half-width units. Floor bounds use N m. |
| policy.csv | Best fixed choice, choice per earthquake, choice per case and choice after the four readings. |
| subset_events.csv and subset_summary.csv | Outcomes for each of the 63 nonempty pair sets. The common pair must work for the entire earthquake. Zero, setting and supremum refer to the zero setting, the fitted setting and attainable coverage at some setting. |
| paired_sensors/necessity | Signed directional tests, the exclusions after removing individual pairs, positive profile constructions and the sets preserving the full event counts at every common setting. |

With the supplied data the continuous test has 800 rows, of which 712 meet the precision threshold. Both criteria hold for 36 events at 6 m and 20 events at the pair of 2.5 and 6 m on each mesh. The four-depth problem drops the target and precision constraints. Masks 57, 59, 61 and 63 preserve all 30 and 33 signal-compatible earthquakes on the two meshes. Mask 57 is the only four-pair solution.
