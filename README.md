# An Invariant Drift-Shell Mapping of Jupiter's Inner Magnetosphere

The atlas maps drift shells at fixed values of the first two adiabatic invariants in Jupiter’s combined internal and magnetodisc fields. The repository contains the survey tables, plotting scripts and numerical benchmarks for the paper.

## [Drift-shell atlas](atlas/)

The [atlas](atlas/atlas.csv) covers 800 reference conditions from 1.1 to 9.0 Jupiter radii. The [detailed tables](atlas/) give the selected branches, alternative roots and solver records at each longitude. The [paper survey](atlas/paper_survey.csv) preserves the values used in the paper.

Run `python3 atlas/check.py` to check the table counts and root assignments. The figure and benchmark scripts below were tested with Python 3.13.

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

## Citation

Yoffe, G. (2026). *An Invariant Drift-Shell Mapping of Jupiter's Inner Magnetosphere* (v1.0.0) [Dataset]. Zenodo. [10.5281/zenodo.25736117](https://doi.org/10.5281/zenodo.25736117) · [BibTeX](citation.bib)

## Reuse

The data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original code is distributed under the [MIT License](LICENSE-CODE). The [Nimbus Mono PS fonts](plots/assets/fonts/LICENSE) retain their own terms.
