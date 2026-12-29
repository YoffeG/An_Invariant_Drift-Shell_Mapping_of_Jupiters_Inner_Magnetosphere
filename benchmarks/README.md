# Numerical benchmarks

Run the 18 benchmarks from the repository root with Python 3.13 in a fresh virtual environment.

```sh
cd benchmarks
python -m pip install -r requirements.txt
python run_all.py
```

Each script writes a CSV to `output/`. The runner compares each table with its counterpart in `reference/` using relative and absolute tolerances of 1e-6 and 1e-7.

Run `python run_all.py --direct` to include the CON2020 field-line integrations. To generate a single table, run its script directly, e.g. `python protons.py`.

See [Benchmark methods](METHODS.md) for the corresponding figures, appendices and input conventions.
