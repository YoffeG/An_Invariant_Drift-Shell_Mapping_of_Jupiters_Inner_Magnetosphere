# Figures

Scripts 01–11 reproduce the figures in the paper. Script 12 plots electron and proton crossings between magnetic wells. The scripts use the [archived data](data/README.md) and do not rerun the field or particle integrations.

From the repository root, with Python 3.13:

```sh
cd plots
python -m pip install -r requirements.txt
for script in figure_*.py; do
    python "$script" || exit 1
done
```

Each script writes its PDF in this directory. To run one figure, use `python figure_02.py`. To omit the L* contours in Figure 6, use `python figure_06.py --no-contours`.
