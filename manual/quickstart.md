# Quick start

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) from the project root. The first experiment needs no dataset or model downloads.

## Run the example

```bash
uv sync --locked
uv run --locked citbench --out runs/example
```

Choose a fresh output folder. The example runs ridge GCM alongside six continuous-panel reference tests.

## Read the output

| File | What to check |
|---|---|
| `type1.csv` | Under conditional independence, how often does the test reject at the 5% level? |
| `power.csv` | Under the direction alternative at strength 0.5, how often does it reject? |
| `type1.npz`, `power.npz` | Trial identifiers, decisions and new p-values |
| `config.json` | Method names, seed, design and environment |

Both laws use 1,000 independent datasets with 128 rows and a 384-dimensional conditioning vector. Compare power only after inspecting calibration and the extra information each test uses.

## Check the pipeline with a dummy test

From the terminal, run `uv run --locked citbench --method dummy --seed 42 --out runs/dummy`. In Python, the same control is available as `cb.dummy`.

```python
import citbench as cb

null = cb.type1(cb.dummy, seed=42)
alt = cb.power(cb.dummy, eta=0.5, seed=42)
print(null.summary())
print(alt.summary())
```

`dummy` ignores the data and draws one $p\sim U(0,1)$ per trial. Under **either** hypothesis, $P(p\leq\alpha)=\alpha$. At the 5% level the expected rejection rate is 5%. A finite run can differ from this value.

With identical seeds, method names and trial indices, the two calls deliberately reuse the same random draws. Their dummy decisions match exactly. Use a different seed for independent draws. The dummy is a pipeline check and is excluded from the 55 archived configurations.

[Add your own test](methods.md) · [Check reproducibility](reproduce.md)
