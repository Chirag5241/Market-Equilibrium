"""Build the "Bonds as bets" page from template.html, engine.js and precomputed.json.

Writes:
  research/betting-market/index.html   standalone copy (serve this folder to preview)
  website/betting/notes/index.html     the long notes page on the project site, with the site's top bar
                                       (website/betting/index.html is the short page, written by hand)
  <artifact path>                      optional first argument: the body-only file published as a claude.ai artifact
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
HEAD = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover"></head><body>\n'
TAIL = '\n</body></html>\n'

SITE_CSS = """
html { scroll-padding-top: 64px; }
nav.site { position: sticky; top: 0; z-index: 15; margin-inline: calc(-1 * max(16px, env(safe-area-inset-left, 0px))) calc(-1 * max(16px, env(safe-area-inset-right, 0px)));
  padding-inline: max(16px, env(safe-area-inset-left, 0px)) max(16px, env(safe-area-inset-right, 0px));
  background: color-mix(in srgb, var(--surface) 92%, transparent); backdrop-filter: blur(8px); border-bottom: 1px solid var(--rule); }
nav.site .in { max-width: 1080px; margin: 0 auto; display: flex; align-items: center; gap: 18px; height: 52px; }
nav.site .brand { font: 700 15px var(--f-display); color: var(--fg); text-decoration: none; white-space: nowrap; }
nav.site .links { display: flex; gap: 4px; margin-left: auto; overflow-x: auto; scrollbar-width: none; min-width: 0; }
nav.site .links a { color: var(--fg2); text-decoration: none; font-size: 13px; padding: 6px 10px; border-radius: 6px; white-space: nowrap; }
nav.site .links a:hover { background: var(--bg); color: var(--fg); }
nav.site .links a[aria-current] { color: var(--fg); background: var(--bg); box-shadow: inset 0 -2px 0 var(--accent); }
@media (max-width: 560px) { nav.site .brand { display: none; } nav.site .links { margin-left: 0; } }
"""
SITE_NAV = """<nav class="site" aria-label="Site">
  <div class="in">
    <a class="brand" href="../../">Equilibrium After Shocks</a>
    <div class="links"><a href="../../">Bond market</a><a href="../">Bonds as bets</a><a href="./" aria-current="page">Long notes</a></div>
  </div>
</nav>
"""

def build():
    t = open(os.path.join(HERE, "template.html")).read()
    eng = open(os.path.join(HERE, "engine.js")).read()
    data = json.dumps(json.load(open(os.path.join(HERE, "precomputed.json"))), separators=(",", ":"))
    assert "/*ENGINE*/" in t and "/*DATA*/" in t
    page = t.replace("/*ENGINE*/", eng).replace("/*DATA*/", data)
    out = {os.path.join(HERE, "index.html"): HEAD + page + TAIL}
    site = page.replace("</style>", SITE_CSS + "</style>", 1).replace('<div class="wrap">\n<header class="top">', SITE_NAV + '<div class="wrap">\n<header class="top">', 1)
    assert SITE_NAV in site
    banner = ('<header class="top">\n  <p class="note" style="margin-top:0">These are the long notes, kept for reference. The <a href="../">short page</a> starts again from the basics. '
              'One caution when reading the simulations here: the "truth" line is an assumed post-news probability of 0.45, not an outcome the market could see; '
              'the short page explains why the right benchmark is the market\'s competitive equilibrium.</p>')
    assert site.count('<header class="top">') == 1
    site = site.replace('<header class="top">', banner, 1)
    os.makedirs(os.path.join(ROOT, "website", "betting", "notes"), exist_ok=True)
    out[os.path.join(ROOT, "website", "betting", "notes", "index.html")] = HEAD + site + TAIL
    if len(sys.argv) > 1: out[sys.argv[1]] = page
    for path, text in out.items():
        open(path, "w").write(text)
        print(f"{len(text):>8} bytes  {path}")

if __name__ == "__main__":
    build()
