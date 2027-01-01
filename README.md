# When does foundation equivalence preserve local demand in jacket-supported offshore wind turbines?

[Calculation guide](Data%20and%20Code/README.md) · [Motion archives](https://github.com/persistence2022/6-code-and-data/releases/tag/motion-histories) · [Table data](Tables)

The numerical inputs, comparison results and plotting programs are in `Data and Code`. The response calculations distinguish the recorded earthquake accelerations and the two centrifuge tests from the simulated pile motions and member stresses. The guide gives the input sources, units, sampling rules and third-party terms.

From a local copy of the repository, activate a 64-bit Python environment and run the following commands.

```text
cd "Data and Code"
python -m pip install -r requirements.txt
python -B -X utf8 reproduce_article.py "../../Examples" --mode test
```

For the pile and member stresses, the tests at seven displacement levels and the comparison of sensor layouts, run this command in the same directory. See the [calculation details](Data%20and%20Code/Decision/README.md) for the inputs, the meaning of the output columns and the error bounds. This calculation uses the archived response tables and requires no separate download.

```text
python -B -X utf8 reproduce_article.py "../../LocalDemand" --mode evidence --workers 4
```

The [decision tables](Data%20and%20Code/Decision/results) include combined head loads, the moment gradients between adjacent gauges, error bounds with prescribed head motions alone and the effect of adding one or two gauges. The [station comparison](Tables/TableS31.csv) separates changes in model allowances from changes in gauge depth and instrument precision.

To recover the moments from the archived head motions, run these commands from the same directory. The downloader checks each file part and both reconstructed archives. The input files stay compressed.

```text
python fetch_histories.py
python -B -X utf8 reproduce_article.py "../../Motions" --mode histories
```

Use a different, previously unused output directory for each run. The guide also describes the complete numerical solution, the reproduction of figures and the MATLAB checks. The editable diagrams referenced in the guide accompany the manuscript separately.
