# CITBench

<div class="intro">
<div class="eyebrow">Python library &nbsp; / &nbsp; v{{version}}</div>
<div class="headline" role="heading" aria-level="1"><span class="verb">Benchmark</span> <span class="subject">Conditional independence tests</span></div>
<p>Start with data where X and Y are independent given Z. Then introduce a signal. CITBench measures how often your test raises a false alarm and how often it detects the signal.</p>
<div class="actions"><a href="quickstart.html">Run a benchmark →</a><a href="example-first_test.html">Learn with an example →</a></div>
</div>

## Try it on simulated data

From the project directory, run the example with Python 3.12 and [uv](https://docs.astral.sh/uv/). No external datasets or models are needed.

```bash
uv sync --locked
uv run --locked citbench --out runs/example
```

Open **`type1.csv`** to check false positives under conditional independence. Then open **`power.csv`** to see how often the same tests detect the dependence you introduced.

## One photograph, two captions

<div class="photo-lesson">
<a href="example-first_test.html"><img src="_static/examples/coco-558421.jpg" width="640" height="427" alt="A blue and yellow train rounding a curve near a bridge. Open the caption tutorial."></a>
<div><p>One caption mentions passengers. The other describes the train’s colors. A coin toss determines which detail to favor.</p>
<p>With the photo held fixed, does the chosen caption help you guess how the coin landed?</p>
<a href="example-first_test.html">Work through the four possible draws →</a></div>
</div>

<small>COCO 558421 · <a href="https://www.flickr.com/photos/sideshowmatt/9008706940/">IMG_4800 by Matt Hance</a> · <a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a></small>

## Design your experiment

<div class="routes">
<a href="real-examples.html"><b>01</b><strong>Explore real data ↗</strong><span>See how a photo or sentence becomes one observation.</span></a>
<a href="example-06_dataset.html"><b>02</b><strong>Build a dataset ↗</strong><span>Change the strength of dependence while keeping the same sources.</span></a>
<a href="example-07_test.html"><b>03</b><strong>Build a test ↗</strong><span>Pair a statistic with a calibration using <code>cb.test()</code>.</span></a>
<a href="catalog.html"><b>04</b><strong>Compare methods ↗</strong><span>Browse 55 archived configurations and check what each test knows.</span></a>
</div>

## What can a test miss?

Both tests use the same simulated datasets. One looks at whether a response is above or below its expected value. The other looks at how far away it is. Switch between **Calibration** and **Power**. Which test finds a change in direction?

<iframe class="explorer" title="Interactive conditional independence diagnostics" src="assets/index.html"></iframe>

[Read the results](interpret.md) · [Explore the plots](gallery.md) · [Cite CITBench](citation.md)

```{toctree}
:hidden:
:caption: Get started

quickstart
First tutorial <example-first_test>
```

```{toctree}
:hidden:
:caption: Dataset construction

Real examples <real-examples>
Sampling laws <laws>
Build a dataset <example-06_dataset>
Data and models <data>
```

```{toctree}
:hidden:
:caption: Existing tests

Method catalog <catalog>
Continuous scores <continuous>
Calibration <calibration>
```

```{toctree}
:hidden:
:caption: Custom tests

Connect a test <methods>
Build a test <example-07_test>
```

```{toctree}
:hidden:
:caption: Evaluate

interpret
gallery
reproduce
examples
```

```{toctree}
:hidden:
:caption: Reference

api
cli
citation
references
license
```
