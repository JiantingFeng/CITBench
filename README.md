<p align="center">
  <img src="manual/static/mark.svg" width="84" height="84" alt="CITBench logo">
</p>
<h1 align="center">CITBench</h1>
<p align="center"><strong>Benchmark conditional independence tests in Python.</strong></p>
<p align="center">
  <a href="#install-from-pypi"><img src="manual/static/badges/pypi.svg" alt="PyPI: pending"></a>
  <a href="pyproject.toml"><img src="manual/static/badges/python.svg" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="manual/static/badges/license.svg" alt="License: MIT"></a>
  <a href="https://jiantingfeng.github.io/CITBench/catalog.html"><img src="manual/static/badges/archive.svg" alt="Archive: 55 configurations"></a>
</p>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="notebooks/first_test.ipynb">First tutorial</a> ·
  <a href="https://jiantingfeng.github.io/CITBench/">Documentation</a> ·
  <a href="https://jiantingfeng.github.io/CITBench/api.html">Python API</a> ·
  <a href="https://jiantingfeng.github.io/CITBench/citation.html">Cite CITBench</a>
</p>

How often does your test raise a false alarm? Which kinds of dependence can it detect? CITBench generates datasets where you know whether X and Y are independent given Z.

- **Measure Type I error and power separately** on matched trials.
- **Bring your own test or dataset** using a Python function or a reusable class.
- **Compare with reference tests** on simulations or controlled examples built from images and text.

## Quick start

From the source directory, use [uv](https://docs.astral.sh/uv/) and Python 3.12. The default run needs no external datasets or models.

```bash
uv sync --locked
uv run --locked citbench --out runs/example
```

Check `runs/example/type1.csv` for false positives first. Then open `power.csv` to see how often each test detects the signal. Choose a fresh output folder for each run.

## Install from PyPI

**Coming soon.** Use the source instructions above until CITBench is published. After the first release, choose one of these commands.

```bash
pip install citbench
# or
uv add citbench
```

Planned links · [PyPI project](https://pypi.org/project/citbench/) · [Download wheel or source](https://pypi.org/project/citbench/#files)

## Try your own test

Pass a function that accepts `(x, y, z)` and returns a p-value. Replace the example ridge GCM with your own method.

```python
import citbench as cb
from citbench.examples import ridge_gcm

null = cb.type1(ridge_gcm, trials=1000, workers=2)
alt = cb.power(ridge_gcm, eta=0.5, trials=1000, workers=2)

print(null.summary())
print(alt.summary())
```

The default simulation uses 128 observations and 384 conditioning coordinates. Under the null, X and Y are independent given Z. Under the direction alternative, the sign of the response residual influences which candidate is selected. Both calls use a nominal level of 5%.

## What can a test miss?

Run `uv run --locked citbench plot --out figures` and open `figures/index.html` to explore **two reference rank tests**. Both know the candidate ordering and the null response law. One looks for changes in sign, the other for changes in magnitude.

<p align="center">
  <img src="docs/assets/calibration.png" width="48%" alt="Type I error against nominal level for the two reference tests">
  <img src="docs/assets/power.png" width="48%" alt="Power against direction strength for the same two tests">
</p>

At the 5% level, the sign test rejected 5.8% of null datasets and 88.9% under the direction alternative at strength 0.5. The magnitude test rejected 4.1% and 4.7%, respectively. Each estimate uses 1,000 independent datasets of 128 rows. Error bars show pointwise 95% binomial intervals.

## Learn by doing

| Goal | Start here |
|---|---|
| Understand conditional independence | [One photograph, two captions](notebooks/first_test.ipynb) |
| Create a benchmark | [Build a dataset](notebooks/06_dataset.ipynb) · [Data and models](DATA.md) |
| Design a test | [Build a test](notebooks/07_test.ipynb) · [Choose a calibration](notebooks/05_calibration.ipynb) |
| Compare results | [Custom methods](notebooks/01_compare.ipynb) · [Plots](notebooks/04_plots.ipynb) |
| Check reproducibility | [Verify your environment](notebooks/00_reproduce.ipynb) · [Replay archived decisions](notebooks/03_thesis.ipynb) |

The six continuous-panel reference tests can be rerun. The 55 archived configurations are saved decisions at the 5% level. Comparing a new method on those exact trials requires the matching prepared inputs.

## Citation and license

[Software citation](CITATION.cff) · [Method references](references.bib) · [Build the documentation](manual/README.md)

CITBench is released under the [MIT License](LICENSE). External datasets, example photographs and models retain their own terms.
