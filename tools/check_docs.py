"""Run with Playwright and Chromium after building docs/ (optional CHROMIUM path)."""

import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import sync_playwright

DOCS = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[1] / "docs"
)


def check_contrast(page):
    """Check foreground/background contrast for the actual highlighted tokens."""
    bad = page.locator(".highlight pre").evaluate_all("""blocks => {
        const luminance = color => {
            const rgb = color.match(/[0-9.]+/g).slice(0,3).map(v=>Number(v)/255)
            return rgb.map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4)
                .reduce((v,c,i)=>v+c*[.2126,.7152,.0722][i],0)
        }
        for (const pre of blocks){
            const bg = luminance(getComputedStyle(pre).backgroundColor)
            for(const el of [pre,...pre.querySelectorAll("span")]){
                if(!el.textContent.trim())continue
                const fg = luminance(getComputedStyle(el).color)
                if((Math.max(bg,fg)+.05)/(Math.min(bg,fg)+.05)<4.5)
                    return [el.className, el.textContent.substring(0,30)]
            }
        }
    }""")
    assert not bad, (page.url, bad)


def check_catalog(page):
    """Ensure all method anchors are reachable by name and information group."""
    links = page.locator("a[data-group][href]")
    visible = page.locator("a[data-group]:visible")
    assert visible.count() == 55
    assert len(set(links.evaluate_all("links => links.map(a => a.href)"))) == 55
    group = page.locator("#group")
    for key in ("observed", "response", "assisted"):
        group.select_option(key)
        expected = links.evaluate_all("links => links.map(a => a.dataset.group)").count(key)
        assert 0 < expected == visible.count()
        assert visible.evaluate_all(
            "(links, key) => links.every(a => a.dataset.group === key)", key
        )
    group.select_option("")
    search = page.locator("#filter")
    search.fill("no-such-method-987654")
    assert visible.count() == 0
    search.fill(links.first.locator("code").inner_text())
    assert links.first.is_visible() and visible.count() < 55
    search.fill("")
    assert visible.count() == 55


def check_site(browser, width, height):
    """Check the offline site at a single viewport."""
    context = browser.new_context(viewport={"width": width, "height": height}, offline=True)
    page = context.new_page()
    page.set_default_timeout(10000)
    errors, links, anchors = [], [], {}
    page.on("pageerror", lambda error: errors.append(f"{page.url} {error}"))
    page.on("requestfailed", lambda req: errors.append(f"{req.url} {req.failure}"))
    files = sorted(DOCS.glob("*.html"))
    assert {"index.html", "catalog.html", "gallery.html"} <= {p.name for p in files}
    formulas = highlights = copies = 0
    for path in files:
        page.goto(path.as_uri())
        page.evaluate("""async () => {
            await document.fonts.ready
        }""")
        size = page.evaluate("document.documentElement.scrollWidth")
        assert size <= width + 1, (path.name, width, size)
        assert not errors, errors
        bad = page.locator(".katex-error, merror")
        assert not bad.count(), (path.name, bad.first.text_content())
        math = page.locator(".math")
        assert not page.locator(
            ".math:not(:has(.katex-html)), .math:not(:has(.katex-mathml math))"
        ).count(), path.name
        if math.count():
            assert page.evaluate("document.fonts.check('16px KaTeX_Main')"), path.name
        formulas += math.count()
        highlights += page.locator(".highlight pre span[class]").count()
        copies += page.locator(".highlight button.copybtn").count()
        check_contrast(page)
        if path.name in {"index.html", "api.html"}:
            selector = ".sig" if path.name == "api.html" else ".highlight pre"
            assert page.locator(selector).first.evaluate(
                "el => getComputedStyle(el).fontFamily.includes('Maple Mono')"
            )
            assert page.evaluate("""async () => {
                const fonts = await document.fonts.load('14px "Maple Mono"')
                return fonts.length > 0 && fonts.every(f => f.status === 'loaded')
            }""")
        if path.name == "references.html":
            entries = page.locator(".citation.bib-entry")
            assert entries.count() == len(list((DOCS / "bib").glob("*.bib")))
            assert entries.locator("a.bib-title[href^='https://']").count() == entries.count()
            assert entries.locator("a.bib-download:visible").count() == 0
            button = entries.first.locator(".bib-copy")
            button.focus()
            assert button.evaluate("el => getComputedStyle(el).opacity") == "1"
        if path.name in ("index.html", "real-examples.html", "example-first_test.html"):
            photo = page.locator('article img[src*="coco-558421.jpg"]')
            assert photo.evaluate("el => el.naturalWidth === 640 && el.naturalHeight === 427")
        if path.name == "catalog.html":
            check_catalog(page)
        if path.name == "gallery.html":
            frame = page.frame_locator("iframe")
            frame.locator("svg [tabindex]").first.wait_for(state="visible")
            assert frame.locator("#estimate").inner_text().strip(), path.name
        anchors[path] = set(page.locator("[id]").evaluate_all("els => els.map(el => el.id)"))
        for url in page.locator("a[href]").evaluate_all("els => els.map(a => a.href)"):
            parsed = urlsplit(url)
            if parsed.scheme == "file":
                links.append((path.name, Path(unquote(parsed.path)), unquote(parsed.fragment)))

    for source, target, fragment in links:
        assert target.is_relative_to(DOCS) and target.is_file(), (source, target)
        if fragment and target.suffix == ".html":
            assert fragment in anchors.get(target, ()), (source, target.name, fragment)
    assert formulas >= 300 and highlights and copies, (formulas, highlights, copies)
    assert not errors, errors
    page.goto((DOCS / "search.html").as_uri() + "?q=kci_gamma")
    page.locator('article a[href*="observed.html"]').first.wait_for()
    page.emulate_media(color_scheme="light")
    page.goto((DOCS / "index.html").as_uri())
    assert page.locator(".headline .verb").inner_text() == "Benchmark"
    assert page.locator(".headline .verb").evaluate("""async el => {
        const faces = await document.fonts.load("700 56px Caveat", el.textContent)
        return getComputedStyle(el).fontFamily.startsWith("Caveat") && faces.length === 1
            && faces[0].status === "loaded" && el.offsetWidth <= el.parentElement.clientWidth
    }""")
    assert page.locator(".headline .subject").inner_text() == "Conditional independence tests"
    chart = page.frame_locator(".explorer")
    for _ in range(2):
        page.locator("button.theme-toggle:visible").first.click()
        if page.get_attribute("body", "data-theme") == "dark":
            break
    chart.locator("html.dark").wait_for(state="attached")
    assert chart.locator("body").evaluate("el=>getComputedStyle(el).backgroundColor") == "rgb(24, 24, 24)"
    page.locator("button.theme-toggle:visible").first.click()
    chart.locator("html:not(.dark)").wait_for(state="attached")
    page.emulate_media(color_scheme="dark")
    page.goto((DOCS / "calibration.html").as_uri())
    check_contrast(page)
    assert not errors, errors
    context.close()
    static_page = browser.new_page(
        java_script_enabled=False, offline=True, viewport={"width": width, "height": height}
    )
    static_page.goto((DOCS / "calibration.html").as_uri())
    assert static_page.locator(".katex-html").count() >= 10
    assert static_page.locator(".highlight .kn").count()
    static_page.close()
    print(f"{width}px: {len(files)} pages, {len(links)} local links, {formulas} formulas")


if __name__ == "__main__":
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        for viewport in [(1440, 900), (375, 812)]:
            check_site(browser, *viewport)
        browser.close()
