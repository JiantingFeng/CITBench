# Experiment guides

## Bring a test

**Choose the shortest route.** If your function already returns a p-value, pass it straight to `cb.type1` and `cb.power`. For reusable components, use [Build a dataset](docs/example-06_dataset.html) and [Build a test](docs/example-07_test.html).

| Component | Implement | Result |
|---|---|---|
| `cb.Dataset` | `draw(eta, trial)` | One aligned dataset |
| `cb.Statistic` | `compute(x, y, z)` | A score or a summary |
| `cb.Calibration` | `pvalue(result, *, rng)` | One p-value |
| `cb.Test` | Assemble with `cb.test(score, rule)` | Callable accepted by the evaluators |

**Progress for slow tests**

Interactive runs show one progress bar per hypothesis after half a second. One step means **all methods have finished one dataset**. The count is independent of the number of inner resamples. Parallel workers preserve trial order. Use `progress=True` to force a bar or `progress=False` for silence. The CLI uses `--progress` and `--no-progress` on standard error, leaving CSV output clean.


A test accepts NumPy arrays `X, Y, Z` and returns one scalar p-value in [0, 1]. The built-in panels use two-dimensional X and Z and one-dimensional Y. A randomized test declares an additional keyword argument named `rng` and uses that NumPy generator for every random draw. A mapping of names to callables runs several methods together.

```python
import citbench as cb
from citbench.examples import ridge_gcm

def my_test(x, y, z):
    """Replace the next line with your own test."""
    return ridge_gcm(x, y, z)

null = cb.type1(my_test, progress=True)
alternative = cb.power(my_test, eta=.5, progress=True)
print(null.summary())
print(alternative.summary())

x, y, z = cb.sample("sim384", "direction", .5, trial=7)
comparison = cb.compare(my_test, eta=.5, workers=2)
print(comparison.rows)
print(comparison.differences("my_test"))
```

Save the function in `my_method.py` in the working directory. Use `uv run --locked python -m` to import it from there. Repeat `--method` to add tests.

```sh
uv run --locked python -m citbench type1 --method my_method:my_test --out runs/null
uv run --locked python -m citbench power --method my_method:my_test --eta .5 --out runs/alternative
uv run --locked citbench list
```

The example uses the first X coordinate and all of Z. Its normal approximation may be miscalibrated. Use an adapter for methods returning a statistic and a p-value. A statistic, rejection indicator or fitted estimator alone is insufficient. A failed method stops the run so the denominator cannot silently change.

## Choose the experiment

| Function | What runs | Result |
|---|---|---|
| `sample(panel, mechanism, level, trial=0)` | One controlled continuous-panel dataset | X, Y, Z |
| `type1(test, trials=1000)` | Only the null, strength zero | Evaluation with p-values and Type I error |
| `power(test, eta=.5, trials=1000)` | Only the requested positive strength | Evaluation with p-values and power |
| `compare(test, panel="sim384", eta=0)` | One law, matched to reference trial IDs | Rows, decisions and paired differences |
| `compare(panel="coco_balanced", eta=.5)` | Read reference decisions only | No raw inputs needed |

Pass `draw=generator` to `type1` and `power` for new designs. The generator takes `(strength, trial_index)` and returns three aligned arrays. Specify the law, sampling unit and independent trial seeds before evaluation. Trial indices start at zero. Keep the sample size fixed. The caller must establish conditional independence at zero and dependence at positive strength after encoding. Do not use recorded labels of unknown truth to estimate Type I error or power.

```python
from citbench import CandidateBank, type1, power
from citbench.examples import ridge_gcm

bank = CandidateBank.load("text.npz")
tests = {"ridge": ridge_gcm}
print(type1(tests, draw=bank.draw, workers=2).summary())
print(power(tests, draw=bank.draw, eta=.5, workers=2).summary())
```

## Data and models

See [DATA.md](DATA.md) for download links, file hashes, grouping, model revisions, local encoding commands and the distinction between fresh cohorts and exact replay. The source distribution includes this guide and the notebooks. Raw data, model weights, API logs and private embeddings are excluded.

| Design | Inputs for a new test | Available reference comparisons |
|---|---|---|
| `sim384`, `sim1024` | None | Six continuous-panel procedures |
| `arxiv`, `coco` | Pinned two-view MiniLM or CLIP RN50 input | Same six procedures |
| 12 binary designs listed by `uv run --locked citbench list` | Pinned per-design NPZ containing the original vectors, trial indices and labels | 55 configurations across six datasets |
| New image, text or custom bank | COCO 2017 and CLIP RN50, grouped JSONL and MiniLM or MPNet, or your own encoded arrays | Run registered callables together |

```sh
uv run --locked python -m citbench --bank text.npz --method my_method:my_test --out runs/text
uv run --locked python -m citbench --panel coco_balanced --input coco_balanced.npz \
  --method my_method:my_test --out runs/matched
```

The binary input digests are in [inputs.json](src/citbench/inputs.json). Access to the original prepared files is required to evaluate a new method on those exact trials. Re-encoding public media produces a different benchmark. The 55 archived configurations include variants with different information and calibration rules. They are stored decisions at level .05. They cannot be applied to arbitrary new datasets or recalibrated at another level. The package does not claim exhaustive coverage of the CI literature.

## Laws and interpretation

The null is $H_0:X\perp Y\mid Z$. Each continuous-panel dataset has 128 independent rows. The simulated panels use independent standard Gaussian Z vectors of dimension $p$ and candidates $X_j=Z+\sqrt{p}\,e_j$. There are four slots at $p=384$ and five at $p=1024$. In real panels one row corresponds to a fixed source and a fresh interpolation of two views. Each source supplies only its own candidates.

For direction and amplitude, $Y=m(Z)+V$ with a standard normal residual $V$. Given $V$, the probability of selecting rank $j$ is

$$
P(J=j\mid V,Z)=\frac{1+\eta a_j b}{k},\qquad a_j=\frac{2j-1-k}{k}.
$$

Direction uses $b=\mathrm{sign}(V)$. Amplitude uses $b=2\mathbf{1}\{|V|>\Phi^{-1}(0.75)\}-1$. At zero strength the selection is independent of $V$. Otherwise the conditional expectation $E[a_J b\mid Z]=\eta\sum_j a_j^2/k$ is positive. Distinct simulated positions or verified real candidate scores make rank recoverable given $X$ and $Z$. Amplitude dependence preserves the conditional mean of $Y$. Reversal flips orientation with $Z$. Equal-score alternatives use a contrast orthogonal to the scores. Linear and cubic alternatives shift the response mean on a different strength scale.

New fixed banks draw a fair binary $Y$ for each source and use $b=2Y-1$ with average ranks for ties. Equal embeddings must share scores, Z must distinguish sources and at least one source must have a nonconstant score. This preserves uniform marginal slot probabilities and makes the same dependence argument valid on the encoded support. This new law is distinct from the archived binary protocols.

Check Type I error before comparing power. The default alpha is .05. Positive strengths are .25, .5 and 1. The default panel uses direction at strength .5 for the CLI power run. Each reported rate is a Monte Carlo estimate. The trial-level API reports plug-in standard errors and pointwise 95% Clopper–Pearson intervals. The archived unified tables use simultaneous intervals. Paired differences use discordant trials and are descriptive. Avoid equal-level claims under inflated rejection, mixing information sets or selecting a winner on evaluation data. The reference labels identify access to the response law (Y), candidate law (X), scores, directions or ranks. Record any extra information available to a custom method.

## Reproduction and performance

Check a fresh installation with `uv run --locked python -m citbench.repro`. The [first notebook](notebooks/00_reproduce.ipynb) prints the environment, seed keys and expected hashes. Compare raw sample bytes, rounded samples, p-values and decisions separately. The probe covers two strengths and both worker settings. A matching result does not guarantee identical behavior for external code, GPU operations or different model revisions.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked citbench reproduce --panel sim384 --workers 2 --out runs/full
uv run --locked citbench reproduce --panel sim1024 --workers 2 --out runs/full
uv sync --locked --extra notebooks --extra test
uv run --locked --extra test pytest
uv run --locked --extra test python tools/test_notebooks.py
```

The reproduce command regenerates every mechanism, strength and reference test for the selected continuous panel. It writes raw trial blocks, design metadata, checksums, rates, moments and paired contrasts. Real panels also need `--input`. Use `continuous.replay(panel, root)` for integrity-checked recomputation and `continuous.collect(root, check=False)` to produce three CSV byte strings after all four panels finish. Use Python without optimization for the protocol assertions.

Increase `workers` for thread-safe NumPy or compiled tests. Threads share the read-only bank. Each test gets private copies of each dataset. For Python-heavy tests, benchmark the overhead first. Set BLAS threads to one before launching multiple workers. Model preparation supports GPU batches through `--device cuda` with a compatible installation. Test streams depend on seed, method name and trial index. Changing worker count or method order preserves those streams. The generator controls dataset randomness separately. Full replay uses frozen trial keys. Numerical results can vary across BLAS and model versions.

- [01 Compare](notebooks/01_compare.ipynb) runs a custom method and a new candidate bank.
- [02 Continuous](notebooks/02_continuous.ipynb) runs a small experiment. Set phase to main for 1,000 trials per cell.
- [03 Thesis](notebooks/03_thesis.ipynb) rebuilds rates and paired contrasts from packaged decisions. Optional extended checks require a trusted thesis checkout and execute code from it.
- [04 Plots](notebooks/04_plots.ipynb) exports interactive and print diagnostics.
- [05 Calibration](notebooks/05_calibration.ipynb) holds the KCI statistic fixed across three null references.

The binary decisions come from the unified study of 27 December 2026. The continuous ranks come from the four-panel study of 1 January 2027. The extraction scripts in `tools/` require the original research archive. A standalone installation needs neither Git nor the thesis repository for simulation and the packaged comparisons.

## Figures

Run `uv run --locked citbench plot --out figures` to regenerate the [diagnostic gallery](docs/gallery.html). The plots use null p-values, empirical calibration and power across strengths for two rank procedures. Open `figures/index.html` to toggle methods, inspect counts and switch metrics offline. Each figure includes a source CSV, a PDF, an editable SVG and a 320 dpi PNG. The plotting code prefers Latin Modern Roman and uses Inkscape for PDF font embedding when available. Install both for matching typography. Otherwise Matplotlib uses the available fonts and PDF backend.

```python
from citbench import type1, power, plot
from citbench.examples import ridge_gcm

results = [type1(ridge_gcm)]
results += [power(ridge_gcm, eta=t) for t in (.25, .5, 1.)]
plot(results, "my_figures", design="sim384 / direction")
```

