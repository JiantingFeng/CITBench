"""Generate a relocatable Sphinx manual from this checkout and its public API."""

import argparse
import os
from html import escape
from importlib import import_module
from inspect import isclass, isfunction, getdoc
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# The Sphinx and CLI subprocesses must import the same checkout as this builder.
os.environ["PYTHONPATH"] = os.pathsep.join(
    sys.path[:1] + ([os.environ["PYTHONPATH"]] if "PYTHONPATH" in os.environ else [])
)
import citbench as cb
from citbench import reference

MANUAL = ROOT / "manual"
CHART = '<iframe class="explorer" title="Interactive diagnostics" src="assets/index.html"></iframe>'


def api_reference():
    """Document exports and locally defined public helpers in the user-facing modules."""
    lines = [
        "Python API",
        "==========",
        "",
        "The signatures and descriptions below come from the package in this release.",
        "Use :func:`citbench.type1` for the null and :func:`citbench.power` for one alternative.",
        "",
    ]
    groups = {
        "Public interface": "citbench",
        "Statistics": "statistics",
        "Calibration": "calibration",
        "Continuous experiments": "continuous",
        "Comparisons": "compare",
        "Reference tables": "reference",
        "Plotting": "plots",
        "Example tests": "examples",
        "Reproducibility": "repro",
        "Archive checks": "archive",
        "Text preparation": "text",
        "Image preparation": "coco",
    }
    seen = set()
    for label, name in groups.items():
        module = cb if name == "citbench" else import_module(f"citbench.{name}")
        names = (
            cb.__all__
            if module is cb
            else sorted(
                key
                for key, obj in vars(module).items()
                if not key.startswith("_")
                and key != "main"
                and (isfunction(obj) or isclass(obj))
                and obj.__module__ == module.__name__
                and obj not in seen
            )
        )
        if not names:
            continue
        lines.extend([label, "-" * len(label), ""])
        for key in names:
            obj = getattr(module, key)
            if not getdoc(obj):
                raise ValueError(f"Missing public docstring for {key}")
            seen.add(obj)
            kind = "autoclass" if isclass(obj) else "autofunction"
            lines.append(f".. {kind}:: {module.__name__}.{key}")
            if isclass(obj):
                lines.append("   :members:")
            lines.append("")
    return "\n".join(lines)


def catalog(source):
    """Link all archived method identifiers to the exact place they are described."""
    data, _ = reference._load()
    cards = []
    for group, title in (
        ("observed", "Observed data"),
        ("response", "Known response law"),
        ("assisted", "Additional inputs"),
    ):
        body = (ROOT / "guide" / f"{group}.md").read_text()
        for method, (label, info) in zip(data["methods"], data["labels"], strict=True):
            if group != {"Y": "response", "observed": "observed"}.get(info, "assisted"):
                continue
            tag = f"`{method}`"
            # A citation key may be identical to the adapter ID (e.g. rcit).
            occurrence = re.compile(r"(?<!\})" + re.escape(tag))
            if not occurrence.search(body):
                raise ValueError(f"Missing method description for {method}")
            anchor = "method-" + method
            body = occurrence.sub(
                f'<code class="method" id="{anchor}">{method}</code>', body, count=1
            )
            cards.append(
                f'<a data-group="{group}" href="{group}.html#{anchor}"><strong>{escape(label)}</strong> <code>{method}</code> <span>{escape(info)}</span></a>'
            )
        (source / f"{group}.md").write_text(
            f"# {title}\n\n[← All configurations](catalog.md)\n\n{body}"
        )
    if len(cards) != len(set(data["methods"])) or len(cards) != 55:
        raise ValueError("Expected the complete 55-configuration archive")
    (source / "catalog.md").write_text(
        """# Method catalog

Compare 55 archived configurations across 12 binary designs. Select a method to read its statistic, calibration, information requirements and limitations. Each decision was recorded at the 5% level.

To run new tests, see [KCI and ridge GCM](calibration.md) and [the six continuous scores](continuous.md).

<div class="filters">
<input type="search" id="filter" placeholder="Filter by name or ID" aria-label="Filter methods">
<select id="group" aria-label="Information available"><option value="">All information sets</option><option value="observed">Observed data</option><option value="response">Known response law</option><option value="assisted">Additional inputs</option></select>
<span id="total" aria-live="polite">55 / 55</span></div>
<p id="empty" hidden>No matches. Try a shorter name or a different information set.</p>
<div class="catalog">
"""
        + "\n".join(cards)
        + "\n</div>\n"
    )


def notebooks(source, extra):
    """Render the full explanation and code and ship the original notebook separately."""
    shutil.copytree(ROOT / "notebooks", extra / "notebooks")
    entries = []
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text())["cells"]
        blocks = []
        for cell in cells:
            text = "".join(cell["source"]).strip()
            if path.stem == "first_test" and cell.get("attachments"):
                import base64

                image = "coco-558421.jpg"
                data = base64.b64decode(cell["attachments"][image]["image/jpeg"], validate=True)
                if data != (MANUAL / "static/examples" / image).read_bytes():
                    raise ValueError("The tutorial photo differs from its archived source")
                text = text.replace(f"attachment:{image}", f"static/examples/{image}")
            blocks.append(f"```python\n{text}\n```" if cell["cell_type"] == "code" else text)
        title, _, intro = blocks[0].partition("\n")
        blocks[0] = (
            f'{title}\n\n<a href="notebooks/{path.name}" download>Download {path.name} ↓</a>\n\n{intro}'
        )
        key = "example-" + path.stem
        (source / f"{key}.md").write_text("\n\n".join(blocks))
        if path.stem in {"first_test", "06_dataset", "07_test"}:
            continue
        short_titles = {
            "00": "Reproducibility check",
            "01": "Custom tests",
            "02": "Continuous panels",
            "03": "Archive replay",
            "04": "Diagnostic plots",
            "05": "Calibration",
        }
        entries.append(f"{short_titles.get(path.stem[:2], title.lstrip('# '))} <{key}>")
    (source / "examples.md").write_text(
        """# Notebooks

**Start here.** [Your first test](example-first_test.md) → [Build a dataset](example-06_dataset.md) → [Build a test](example-07_test.md).

Each lesson has a downloadable notebook. Start JupyterLab from the project root.

```bash
uv sync --locked --extra notebooks
uv run --locked --extra notebooks jupyter lab
```

```{toctree}
:maxdepth: 1

"""
        + "\n".join(entries)
        + "\n```\n"
    )


def citation_pages(source, extra, version):
    """Build the software citation and downloadable records from one source each."""
    from pybtex.database import BibliographyData, parse_file
    import yaml

    cff = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    if cff["version"] != version:
        raise ValueError("CITATION.cff version must match pyproject.toml")
    (author,) = cff["authors"]
    name = f"{author['family-names']}, {author['given-names']}"
    title = cff["title"]
    citation = f"{name}. *{title}*. Version {version} [Computer software]."
    bibtex = (
        "@misc{citbench,\n"
        f"  author = {{{name}}},\n"
        f"  title = {{{{{title}}}}},\n"
        f"  version = {{{version}}},\n"
        f"  howpublished = {{Computer software, version {version}}}\n"
        "}"
    )
    (extra / "citbench.bib").write_text(bibtex + "\n")
    shutil.copyfile(ROOT / "CITATION.cff", extra / "CITATION.cff")
    (source / "citation.md").write_text(
        (MANUAL / "citation.md")
        .read_text()
        .replace("{{citation}}", citation)
        .replace("{{bibtex}}", bibtex)
    )
    for target in (source, extra):
        shutil.copyfile(ROOT / "references.bib", target / "references.bib")
    (extra / "bib").mkdir()
    entries = parse_file(str(ROOT / "references.bib")).entries
    for key, entry in entries.items():
        if not re.fullmatch("[a-z0-9]+", key):
            raise ValueError(f"Unsafe bibliography ID {key!r}")
        record = BibliographyData(entries={key: entry})
        (extra / "bib" / f"{key}.bib").write_text(record.to_string("bibtex"))
    for page in ("quickstart", "interpret", "references", "real-examples"):
        shutil.copyfile(MANUAL / f"{page}.md", source / f"{page}.md")


def focus_pages(source):
    """Lead with the decision and keep page-specific sources available on demand."""
    tips = (MANUAL / "briefs.md").read_text().split("# ")[1:]
    for tip in tips:
        name, _, summary = tip.partition("\n")
        path = source / f"{name}.md"
        title, _, body = path.read_text().partition("\n")
        path.write_text(
            f"{title}\n\n:::{{container}} keypoint\n{summary.strip()}\n:::\n\n{body.lstrip()}"
        )
    tutorial = source / "example-first_test.md"
    tutorial.write_text(
        tutorial.read_text().replace(
            "[COCO Captions dataset](https://arxiv.org/abs/1504.00325)",
            "COCO Captions dataset {cite:p}`coco`",
        )
    )
    for page in source.glob("*.md"):
        text = page.read_text()
        if page.name == "example-05_calibration.md":
            text = text.replace(
                "[Zhang et al., section 3.4](https://arxiv.org/pdf/1202.3775)",
                "{cite:t}`kci`, Section 3.4",
            )
        if "{cite:" not in text:
            continue
        page.write_text(
            text
            + """

<details class="bib-local">
<summary>References on this page</summary>

```{bibliography}
:filter: docname in docnames
:list: bullet
```

</details>
"""
        )
    with (source / "catalog.md").open("a") as catalog_file:
        catalog_file.write("""
```{toctree}
:hidden:

Observed data only <observed>
Known response law <response>
Additional inputs <assisted>
```
""")


def prepare(source):
    """Assemble MyST pages and their offline assets in a clean staging directory."""
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    shutil.copytree(MANUAL / "static", source / "static")
    extra = source / "extra"
    extra.mkdir()
    math = MANUAL / "node_modules/katex"
    subprocess.run(
        ["bun", "install", "--frozen-lockfile", "--ignore-scripts"], cwd=MANUAL, check=True
    )
    target = source / "static/katex"
    target.mkdir()
    shutil.copyfile(math / "dist/katex.min.css", target / "katex.min.css")
    shutil.copytree(math / "dist/fonts", target / "fonts")
    shutil.copyfile(math / "LICENSE", target / "LICENSE.txt")
    shutil.copyfile(ROOT / "src/citbench/inputs.json", extra / "inputs.json")
    cb.plot(out=extra / "assets")
    citation_pages(source, extra, version)
    notebooks(source, extra)
    catalog(source)
    (source / "index.md").write_text(
        (MANUAL / "index.md").read_text().replace("{{version}}", version)
    )
    (source / "api.rst").write_text(api_reference())
    (source / "license.md").write_text(
        "# MIT License\n\n```text\n"
        + (ROOT / "LICENSE").read_text()
        + "\n```\n\nExternal data and model terms remain separate. <a href='_static/katex/LICENSE.txt'>KaTeX license</a> · <a href='_static/maple/LICENSE.txt'>Maple Mono license</a> · <a href='_static/caveat/OFL.txt'>Caveat license</a>."
    )
    readme = (MANUAL / "experiments.md").read_text()
    parts = {p.splitlines()[0]: p.partition("\n")[2] for p in readme.split("\n## ")[1:]}
    examples = parts["Bring a test"].split("Save the function")[1]
    out = subprocess.check_output([sys.executable, "-m", "citbench", "--help"], text=True)
    pages = {
        "methods": (
            "Add a test",
            re.sub(r"\(docs/(example-\w+)\.html\)", r"(\1.md)", parts["Bring a test"])
            + "\n## Custom designs\n"
            + parts["Choose the experiment"],
        ),
        "cli": (
            "Command line",
            "Run these commands from your installed environment.\n\n```text\n"
            + out
            + "\n```\n\nSave a test"
            + examples,
        ),
        "data": (
            "Data and models",
            parts["Data and models"]
            .split("\n\n", 1)[1]
            .replace(
                "[inputs.json](src/citbench/inputs.json)",
                '<a href="inputs.json" download>inputs.json</a>',
            )
            + "\n"
            + (ROOT / "DATA.md").read_text().partition("\n")[2],
        ),
        "reproduce": (
            "Reproducibility",
            re.sub(
                r"\(notebooks/(\w+).ipynb\)",
                r"(example-\1.md)",
                parts["Reproduction and performance"],
            ),
        ),
        "laws": (
            "Statistical design",
            "## Null and alternatives\n"
            + parts["Laws and interpretation"]
            .replace("New fixed banks", "## Candidate banks\n\nNew fixed banks")
            .replace("Check Type I error", "## Monte Carlo uncertainty\n\nCheck Type I error"),
        ),
        "calibration": ("Statistics and calibration", (ROOT / "guide/calibration.md").read_text()),
        "continuous": (
            "Continuous scores",
            (ROOT / "guide/continuous.md").read_text().replace(".html)", ".md)"),
        ),
    }
    gallery = (
        CHART
        + "\n\n"
        + parts["Figures"].replace("[diagnostic gallery](docs/gallery.html)", "diagnostic gallery")
    )
    for key, title, caption in [
        (
            "histogram",
            "Null p-values",
            "The dotted line marks uniform bin mass. Discrete tests may yield nonuniform p-values.",
        ),
        (
            "calibration",
            "Calibration",
            "Compare the empirical rejection rate with the dotted diagonal under conditional independence.",
        ),
        (
            "power",
            "Power",
            "Compare these curves with the null calibration above. The nominal level is 5%.",
        ),
    ]:
        links = " · ".join(
            f'<a href="assets/{key}.{ext}" download>{ext.upper()}</a>'
            for ext in ("csv", "pdf", "svg", "png")
        )
        gallery += f'\n\n## {title}\n\n{caption}\n\n<img src="assets/{key}.png" alt="{title}" class="plate">\n\n{links}\n'
    pages["gallery"] = ("Plot gallery", gallery)
    for name, (title, body) in pages.items():
        (source / f"{name}.md").write_text(f"# {title}\n\n{body}\n")


def main():
    """Publish a successful strict Sphinx build to the local output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    out = parser.parse_args().out
    with TemporaryDirectory(dir=ROOT) as temp:
        src = Path(temp) / "source"
        site = Path(temp) / "site"
        src.mkdir()
        shutil.copyfile(MANUAL / "conf.py", src / "conf.py")
        prepare(src)
        focus_pages(src)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-W",
                "-q",
                "-b",
                "html",
                "-c",
                str(src),
                "-d",
                str(Path(temp) / "doctrees"),
                str(src),
                str(site),
            ],
            check=True,
        )
        api = (site / "api.html").read_text()
        for key in cb.__all__:
            if f'id="citbench.{key}"' not in api:
                raise RuntimeError(f"Missing public API entry for {key}")
        sources = {item.stem for item in (site / "bib").glob("*.bib")}
        pages = "\n".join(item.read_text() for item in site.glob("*.html"))
        cited = set(re.findall(r"references\.html#ref-([a-z0-9]+)", pages))
        if not sources or cited != sources or "{cite:" in pages:
            raise RuntimeError(f"Unresolved or uncited entries: {sorted(cited ^ sources)}")
        shutil.copytree(site, out, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
