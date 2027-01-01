# Build and publish CITBench documentation

From the repository root, use Python 3.12 and Bun 1.3.6.

```sh
uv sync --locked --extra docs
uv run --locked --extra docs playwright install chromium
uv run --locked --extra docs python tools/docs.py --out _site
uv run --locked --extra docs python tools/check_docs.py _site
```

Open `_site/index.html` directly. Use `uv lock` after intentional dependency changes and commit the updated `uv.lock`. The first build fetches the locked KaTeX bundle with Bun. Browsing needs no network. The default build target is `docs/`. For deployment, always choose a fresh directory. The release workflow builds from source and ignores prebuilt HTML.

## Source map

- `manual/index.md`, `manual/static/` and `manual/conf.py` define the landing page, styles and Sphinx configuration.
- `tools/docs.py` reads the checked-out package, `manual/experiments.md`, DATA, guides and notebooks. Every public export in `citbench.__all__` gets an API entry. Functions in the listed submodules are discovered by introspection. Register a new public submodule in `api_reference()` if it needs its own section.
- `sphinx.ext.autodoc` reads signatures and docstrings. The CLI page uses live help. Keep examples and explanations in sync when a method changes behavior.
- The build fails on Sphinx warnings, missing API entries, missing method descriptions and broken local links in browser checks.

## GitHub Pages

1. Upload the **whole project**, including the hidden `.github/workflows/publish.yml` file. Keep the workflow on the default branch and in the release tag. A source distribution intended for pip installation is separate from the repository.
2. In repository Settings → Pages → Build and deployment choose **GitHub Actions**. If the github-pages environment has deployment restrictions, allow your release tags. Review public visibility before enabling the site.
3. Pull requests and pushes to main check the site without deploying it. A manual run on main also deploys the documentation. On publishing a GitHub Release (including a pre-release), CI checks out its tag, compares the tag with the package version, builds in a clean directory and checks Chromium at desktop and mobile widths.
4. Use tags such as `v0.1.0` for package version `0.1.0`. Creating a tag alone does not publish the site. A published release updates the single live site. The deployment job reports its URL.

No personal token is required. The build has read-only repository permissions. The Pages and PyPI jobs receive separate, short-lived identities.

## Local fonts

The four unmodified Maple Mono WOFF2 files and their SIL Open Font License come from [Maple Mono v8.1](https://github.com/subframe7536/maple-font/releases/tag/v8.1). The SHA-256 digest of MapleMono-Woff2.zip is `11f46ffcd0e0bd3136edb428589e66693491b3f923f701224085afc19809fe7a`. KaTeX supplies its own mathematical fonts and semantic MathML. No requests to external font services are needed.

The homepage word “Benchmark” uses [Caveat Bold](https://fonts.google.com/specimen/Caveat), bundled locally under the SIL Open Font License. The [original TTF](https://fonts.gstatic.com/s/caveat/v23/WnznHAc5bAfYB2QRah7pcpNvOx-pjRV6SII.ttf) has SHA-256 digest `f4365d9874c1b64026aca48786cf835a5decf2c740c06de04dbb05ce8c93ff37`.

## Example media

The original photograph in the first tutorial is [IMG_4800 by Matt Hance](https://www.flickr.com/photos/sideshowmatt/9008706940/), COCO 2017 validation image 558421, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). SHA-256 is `a463f447780b1b298897f4d100482f70d709fcb6c85b7b082883c842cd9d2a98`. [COCO Consortium captions](https://cocodataset.org/dataset/termsofuse.htm) are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The photo and captions retain their own terms, separate from the software license.

## Release checklist for the two project pages

- GitHub renders `README.md` with repository-relative artwork. Keep the pending PyPI badge until the first public release. Once the release is live, update the installation notice and replace the pending badge with the published version badge and, if desired, a monthly downloads badge.
- PyPI displays `PYPI.md`. Its links use the public repository and Pages URLs. Before the first upload, verify the default branch is `main`, the logo is public, and the documentation has been deployed. Test the built distribution with `uvx twine check --strict dist/*` in a fresh build directory.

## Publishing a stable release

Configure a PyPI Trusted Publisher for GitHub owner `JiantingFeng`, repository `CITBench`, workflow `publish.yml` and environment `pypi`. Before the first upload, add a pending publisher in the PyPI account settings. Keep the environment restricted to release tags.

Publish a GitHub Release with tag `v` followed by the exact package version. The workflow validates the tag, runs tests and notebooks, checks the documentation and smoke-tests a fresh wheel installation. Stable releases deploy Pages and then publish the checked wheel and source archive using OIDC. A GitHub pre-release skips PyPI. Re-run failed jobs after fixing an authorization problem. Never replace an existing PyPI distribution.
