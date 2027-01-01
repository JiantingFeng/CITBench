<p align="center"><img src="https://raw.githubusercontent.com/JiantingFeng/CITBench/main/manual/static/mark.svg" width="84" height="84" alt="CITBench logo"></p>

# CITBench

**Benchmark conditional independence tests in Python.** Measure false positives and power on matched trials where you control the strength of dependence. Use the built-in simulations, supply your own dataset or plug in a test that returns a p-value.

[Documentation](https://jiantingfeng.github.io/CITBench/) · [Python API](https://jiantingfeng.github.io/CITBench/api.html) · [Notebooks](https://github.com/JiantingFeng/CITBench/tree/main/notebooks) · [Source](https://github.com/JiantingFeng/CITBench)

## Install

Requires Python 3.12 or later. Choose one command.

```bash
pip install citbench
# or
uv add citbench
```

## Run your first benchmark

```bash
citbench --out runs/example
```

The default simulation needs no external data. Check `type1.csv` for false positives under conditional independence, then `power.csv` for detection under the direction alternative at strength 0.5. The nominal level is 5%, with 1,000 datasets of 128 rows per hypothesis.

## Test the interface

```python
import citbench as cb

null = cb.type1(cb.dummy, seed=42)
alt = cb.power(cb.dummy, eta=0.5, seed=42)
print(null.summary())
print(alt.summary())
```

The dummy ignores the data and returns a uniform random p-value. With the same seed and trial IDs, it gives identical decisions under both laws. Replace it with your own test to measure sensitivity to the signal.

The package includes six continuous-panel reference procedures and saved decisions for 55 configurations. Comparing new methods on the original real-data trials requires the matching prepared inputs. See the [data guide](https://jiantingfeng.github.io/CITBench/data.html) and [citation guide](https://jiantingfeng.github.io/CITBench/citation.html).
