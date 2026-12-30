# Structural model, modal basis and pile depth resolution

## Fig. 2

The full article package includes the editable drawing in `../../../Figures/Main_Manuscript/Sources/Fig2.pptx`. The coordinates, connectivity, tube properties and reference pile head matrix in the Fig2 directory were extracted and reorganized from the [public jacket model](https://github.com/mmrocze2/IEA-15-240-RWT/tree/da77a393569b6c5ddf7aa424e5b0a92d37eba833/OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth) described by [Mroczek et al.](https://doi.org/10.5194/wes-8-807-2023). The upstream license accompanies the numerical input files.

The joint coordinates are in metres relative to mean sea level. Member endpoints refer to joint IDs and section numbers refer to the property file. The six coordinates of the head matrix comprise three translations and three rotations about the global axes, in that order. Forces are in newtons, moments in newton metres, displacements in metres and rotations in radians. Drawing positions in objects.csv are in points. The colours are hexadecimal RGB values.

## Table 1

Modal_data.csv contains the model outputs used by the table. Run the following command from this directory with Python. The program writes the full precision table to standard output and uses only the standard library.

```text
python make_table.py
```

Table1.csv contains the corresponding values before display rounding. Division by 1000 converts support mass from kilograms to tonnes. Multiplication by 100 converts the retained effective mass fraction along the second horizontal axis to a percentage. The natural frequency is in hertz. Active coordinates and retained modes are integer counts. The table reports mass per horizontal axis.

## Pile depth resolution

Depth_envelopes.npz contains simulated peak resultant moments in MN m at each section. The two arrays primary_MNm and fine_MNm are indexed by the event and model pair, pile head and depth. The event and model arrays identify the rows. The pile heads are 16, 17 and 18. Depth increases from 0 to 65 m below the mudline. The depth vectors z_primary_m and z_fine_m have increments of 0.5 and 0.25 m. Each sectional value is the temporal maximum of the norm of the two simultaneous bending components. The comparison covers 59 earthquakes applied along Y for P80d5 and P80d8. Both solutions use eight elements per jacket member and one element per tower segment.

Run the following command with Python and NumPy to reproduce Depth_comparisons.csv from the enclosed envelopes.

```text
python compare_depths.py
```

The first three numerical columns give the maximum over the three piles on the primary mesh, on the fine mesh restricted to the same sections and on the full fine mesh. The next three columns give percentage changes.

- change_common_pct compares the primary peak with the fine peak at common sections. The denominator is the fine peak on those sections.
- missed_fine_peak_pct gives the fraction of the full fine peak missed by sampling the fine solution every 0.5 m.
- change_all_pct compares the primary peak with the full fine peak using the latter as denominator.

The first and third comparisons use absolute differences. The second uses the same solution for both sets of sections. Maxima over cases can occur in different earthquakes.

To extract the envelopes again from a complete set of model outputs, supply the directory containing production/results/main, results/dates, results/new and results/fine. The optional output name must be unused.

```text
python compare_depths.py --source "../../../../Analysis/Mechanics/Data and Code" --save "../../../../extracted.npz"
```

The extraction pairs the two meshes by earthquake and model. It reads pile_depth_MNm from the corresponding Y histories. The file integrity check uses the standard library function `hashlib.file_digest`.
