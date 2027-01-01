# How to cite

**Cite the software and the methods separately.** Use the version you ran. Include the source datasets and encoders when you use a real-data panel.

## CITBench

{{citation}}

<a href="citbench.bib" download>Download BibTeX</a> · <a href="CITATION.cff" download>Download CITATION.cff</a>

```bibtex
{{bibtex}}
```

## Which papers should I cite?

- **Test statistic.** Cite the original statistic. Describe changes to the kernels, split or estimator.
- **Calibration.** Cite the null approximation or randomization procedure. State whether the conditional law was known or estimated.
- **Archived results.** Give the design and method ID. Say whether you summarized saved decisions or reran the test.

For example, a paired KCI analysis could be described as follows.

> We used CITBench to compare two calibrations of the same kernel statistic, adapted from {cite:t}`kci`. One used a moment-matched Gamma approximation. The other used conditional randomization {cite:p}`crt` with the known response law and 199 resamples.

[Find a method](catalog.md) · [All references](references.md)
