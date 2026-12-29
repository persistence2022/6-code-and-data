# Static inputs for the reference jacket

The three-legged jacket follows [Mroczek, Arwade and Lackner](https://wes.copernicus.org/articles/8/807/2023/) and the associated [reference model](https://github.com/mmrocze2/IEA-15-240-RWT/tree/da77a393569b6c5ddf7aa424e5b0a92d37eba833/OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth). [Gaertner et al.](https://doi.org/10.2172/1603478) describe the reference turbine. The upstream licence is reproduced in `LICENSE.txt`. The seven text files, the licence and the repository tree in `upstream` preserve the input to the extraction. The CSV tables contain selected and derived quantities.

## Extraction

From the enclosing Mechanics directory named `Data and Code`, run the following command. It uses the local repository tree and checks the extracted tables in a temporary directory. It also checks the archived drift ordinates.

```text
python -B -X utf8 check_inputs.py
```

The extraction routine is `input/stage1/extract_reference.py`. It parses text files without running the upstream solver. The file `reference_inputs.csv` gives the source addresses, sizes, Git object identifiers and SHA256 digests.

## Quantities

* `joints.csv` contains joint identifiers and three coordinates in metres. The three upper joints connect rigidly to a transition reference point at elevation 30 m. Joints 16 to 18 are at elevation −60 m.
* `members.csv` specifies the end joints, section and type of every tubular member, including the three 1 m stubs near the mudline.
* `properties.csv` gives elastic and shear moduli in Pa, density in kg/m³ and diameter and wall thickness in m.
* `pile_stiffness.csv` gives a six by six static matrix per pile head. The three translations in m precede the rotations in rad. Forces are in N and moments in N m. The sign of translation and rotation coupling depends on the global axis of rotation.
* `mass_by_member.csv` uses the annular area, centreline length and material density. The calculation uses the full member lengths and excludes sleeves, connectors, coatings and grout.
* `reference_checks.csv` summarizes elevations, mass and pile-head stiffness.

The geometry defines both the jacket with the reported coordinates and its projection onto threefold rotational symmetry. The static calculation with a rigid arm tests equilibrium and compliance. Dynamic drift calculations use the flexible tower and the mass model described in the article. The beam formulation uses the shear correction in the [SubDyn reference implementation](https://github.com/OpenFAST/openfast/blob/v4.1.2/modules/subdyn/src/SD_FEM.f90#L1025-L1031).
