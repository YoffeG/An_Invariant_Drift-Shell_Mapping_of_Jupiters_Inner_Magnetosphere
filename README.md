# An Invariant Drift-Shell Mapping of Jupiter's Inner Magnetosphere

The data and Python scripts here reproduce the figures and numerical checks in the paper. Both sets of scripts were tested with Python 3.13.

## [Figures](plots/)

Scripts 01–11 draw the figures from archived data. Script 12 shows electron and proton crossings between magnetic wells. Each script writes a PDF alongside the source file.

To reproduce Figure 2, for example, run these commands from the repository root:

```sh
cd plots
python -m pip install -r requirements.txt
python figure_02.py
```

## [Benchmarks](benchmarks/)

The benchmark scripts write 18 tables to `benchmarks/output/` and compare them with the [reference tables](benchmarks/reference/). The [methods](benchmarks/METHODS.md) list the scripts by figure and appendix.

From the repository root, in a fresh virtual environment:

```sh
cd benchmarks
python -m pip install -r requirements.txt
python run_all.py
```

To repeat the CON2020 field-line integrations and check the 19th table, run `python run_all.py --direct`.
