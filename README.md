# When does foundation equivalence preserve local demand in jacket-supported offshore wind turbines?

[Calculation guide](Data%20and%20Code/README.md) · [Motion archives](https://github.com/persistence2022/6-code-and-data/releases/tag/motion-histories) · [Table data](Tables)

The numerical inputs, comparison results and plotting programs are in `Data and Code`. The response calculations distinguish the recorded earthquake accelerations and the two centrifuge tests from the simulated pile motions and member stresses. The guide gives the input sources, units, sampling rules and third-party terms.

From a local copy of the repository, activate a 64-bit Python environment and run the following commands.

```text
cd "Data and Code"
python -m pip install -r requirements.txt
python -B -X utf8 reproduce_article.py "../../Examples" --mode test
```

For the pile and member stresses, the centrifuge comparison, the two sensor layouts and the choice of section spacing, run the following command in the same directory. See the [calculation details](Data%20and%20Code/Decision/README.md) for the inputs, the meaning of the output columns and the error bounds. This calculation uses the archived response tables and requires no separate download.

```text
python -B -X utf8 reproduce_article.py "../../LocalDemand" --mode evidence --workers 4
```

To recover the moments from the archived head motions, run these commands from the same directory. The downloader checks each file part and both reconstructed archives. The input files stay compressed.

```text
python fetch_histories.py
python -B -X utf8 reproduce_article.py "../../Motions" --mode histories
```

Use a different, previously unused output directory for each run. The guide also describes the complete numerical solution, the reproduction of figures and the MATLAB checks. The editable diagrams referenced in the guide accompany the manuscript separately.
