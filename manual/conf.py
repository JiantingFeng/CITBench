"""Configuration for the offline CITBench reference manual."""

from pathlib import Path
import tomllib

project = html_title = "CITBench"
author = "Jianting Feng"
copyright = "2027, Jianting Feng"
release = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"][
    "version"
]
extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx_copybutton", "sphinxcontrib.bibtex"]
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 2
myst_dmath_double_inline = False
html_theme = "furo"
html_theme_options = {
    "top_of_page_buttons": [],
    "light_css_variables": {
        "color-brand-primary": "#222222",
        "color-brand-content": "#222222",
        "color-background-secondary": "#f6f6f5",
        "color-foreground-primary": "#171717",
        "color-foreground-secondary": "#505050",
        "color-link": "#222222",
        "color-background-border": "#e4e1db",
        "color-link--hover": "#694d00",
    },
    "dark_css_variables": {
        "color-brand-primary": "#ffdc60",
        "color-brand-content": "#ffdc60",
        "color-background-primary": "#181818",
        "color-background-secondary": "#111111",
        "color-link": "#ffdc60",
        "color-link--hover": "#ffefb3",
    },
}
html_static_path = [str(Path(__file__).parent / "static")]
html_extra_path = [str(Path(__file__).parent / "extra")]
html_css_files = ["katex/katex.min.css", "manual.css"]
html_js_files = ["catalog.js"]
html_favicon = "static/mark.svg"
html_copy_source = False
html_show_sourcelink = False
html_use_index = False
html_last_updated_fmt = None
autodoc_typehints = "signature"
autodoc_preserve_defaults = True
html_theme_options["light_css_variables"]["font-stack"] = (
    'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif'
)
html_theme_options["dark_css_variables"]["font-stack"] = html_theme_options["light_css_variables"][
    "font-stack"
]
html_show_search_summary = False  # file:// cannot fetch snippets from sibling pages.

html_math_renderer = "katex"


def render_math(app, tree, docname):
    """Render a page of TeX in one Bun call. Invalid input stops the build."""
    import json
    import subprocess
    from docutils import nodes

    if app.builder.format != "html":
        return
    equations = list(tree.findall(lambda node: isinstance(node, (nodes.math, nodes.math_block))))
    if not equations:
        return
    script = Path(app.confdir).parents[1] / "manual" / "render.mjs"
    data = [(node.astext(), isinstance(node, nodes.math_block)) for node in equations]
    output = subprocess.check_output(["bun", "run", str(script)], input=json.dumps(data), text=True)
    for node, html in zip(equations, json.loads(output), strict=True):
        node["rendered"] = html


def visit_math(writer, node):
    """Emit the prepared visual HTML and semantic MathML without runtime scripts."""
    from docutils import nodes

    tag = "div" if isinstance(node, nodes.math_block) else "span"
    writer.body.append(writer.starttag(node, tag, "", CLASS="math notranslate nohighlight"))
    writer.body.extend((node["rendered"], f"</{tag}>"))
    raise nodes.SkipNode


def setup(app):
    """Connect the KaTeX renderer to Sphinx's math nodes."""
    app.add_html_math_renderer("katex", (visit_math, None), (visit_math, None))
    app.connect("doctree-resolved", render_math)
    app.connect("doctree-resolved", reference_links)


bibtex_bibfiles = ["references.bib"]
bibtex_default_style = "plain"
bibtex_cite_id = "ref-{key}"


def format_reference(para, entry):
    """Format the published record while preserving title case and preprint details."""
    from docutils import nodes
    from pybtex.richtext import Text
    from pybtex.style.names.lastfirst import NameStyle

    fields = entry.fields
    style = NameStyle()
    names = [style.format(p, abbr=True).format().render_as("text") for p in entry.persons["author"]]
    if len(names) > 10:
        authors = ", ".join(names[:6]) + ", et al."
    elif len(names) > 1:
        authors = ", ".join(names[:-1]) + (", & " if len(names) > 2 else " & ") + names[-1]
    else:
        authors = names[0]
    title = Text.from_latex(fields["title"]).render_as("text").replace("---", "—")
    url = f"https://doi.org/{fields['doi']}" if "doi" in fields else fields["url"]
    para.children.clear()
    para += nodes.Text(f"{authors} ({fields['year']}). ")
    para += nodes.reference("", title, refuri=url, classes=["bib-title"])
    para += nodes.Text(". ")
    venue = fields.get("journal") or fields.get("booktitle") or fields.get("howpublished")
    if venue:
        para += nodes.emphasis("", Text.from_latex(venue).render_as("text"))
    if "series" in fields:
        para += nodes.Text(", " + fields["series"])
    if "volume" in fields:
        para += nodes.Text(", ")
        para += nodes.emphasis("", fields["volume"])
    if "number" in fields:
        para += nodes.Text(f"({fields['number']})")
    if "pages" in fields:
        para += nodes.Text(", " + fields["pages"].replace("--", "–"))
    if "note" in fields:
        if venue:
            para += nodes.Text(", ")
        para += nodes.Text(Text.from_latex(fields["note"]).render_as("text"))
    para += nodes.Text(".")
    return title


def reference_links(app, tree, docname):
    """Reuse the single-entry download as the offline clipboard payload."""
    from html import escape

    from docutils import nodes
    from pybtex.database import parse_file

    if app.builder.format != "html":
        return
    code_links = {
        "rcit": "https://github.com/ericstrobl/RCIT/tree/7a7fb2be17ca6d8c657c750d435032824d1111a9",
        "rpgcm": "https://github.com/TJ-cyber-kkk/rp-ci/tree/878b61b8642e34835db601708edb966b9bc637a6",
        "blitz": "https://github.com/ericstrobl/BLITZ/tree/cc72285b1cc8d5581ae9e5faacf8cbcf1edc626c",
        "powerkci": "https://github.com/wenjiewang3/PowerKCI/blob/c8c01af2885ca8b9b01e03f589dd92078e709844/PowerKCIModel.py",
    }
    source = Path(app.srcdir)
    entries = None
    for node in tree.findall(lambda n: isinstance(n, (nodes.citation, nodes.list_item))):
        for anchor in node.get("ids", []):
            if anchor.startswith("ref-"):
                key = anchor[4:]
                if entries is None:
                    entries = parse_file(str(source / "references.bib")).entries
                node["classes"].append("bib-entry")
                para = next(node.findall(nodes.paragraph))
                title = format_reference(para, entries[key])
                if key in code_links:
                    para += nodes.reference(
                        "", "Code", refuri=code_links[key], classes=["bib-link"]
                    )
                record = (source / "extra" / "bib" / f"{key}.bib").read_text()
                payload = escape(record).replace("\n", "&#10;")
                para += nodes.raw(
                    "",
                    f'<a class="bib-download" href="bib/{key}.bib" download '
                    f'data-bibtex="{payload}" aria-label="Download BibTeX for {escape(title)}">'
                    "BibTeX</a>",
                    format="html",
                )


from sphinxcontrib.bibtex.plugin import register_plugin
from sphinxcontrib.bibtex.style.referencing import BracketStyle
from sphinxcontrib.bibtex.style.referencing.author_year import AuthorYearReferenceStyle


class AuthorYear(AuthorYearReferenceStyle):
    """Use round parentheses for textual and parenthetical citations."""

    def __init__(self):
        super().__init__(
            bracket_textual=BracketStyle(left="(", right=")"),
            bracket_parenthetical=BracketStyle(left="(", right=")", sep="; "),
        )


register_plugin("sphinxcontrib.bibtex.style.referencing", "citbench", AuthorYear)
bibtex_reference_style = "citbench"
