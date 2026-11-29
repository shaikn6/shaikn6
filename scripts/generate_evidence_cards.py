"""Render offline evidence cards; optionally refresh merged PRs from GitHub."""

import argparse
import itertools
import json
import os
import sys
import textwrap
import urllib.request
from decimal import Decimal
from html import escape

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "profile-assets")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
USERNAME = "shaikn6"
# Lowercase: repository names are compared case-insensitively.
DENYLIST = {"rohangoparaju028/commonml"}
FONT = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
MONO = "ui-monospace, 'SF Mono', Consolas, monospace"
THEMES = {
    "dark": ("#0a0a0b", "#e8e6e1", "#8a8781", "#232320", "#c8b08a", "#39d353"),
    "light": ("#fbf9f5", "#1a1917", "#6f6a60", "#e4dfd5", "#8a6a2f", "#1a7f37"),
}


def upstream_prs(items):
    """Normalize search items and exclude owned and denied repositories."""
    prs = []
    for item in items:
        repo = item["repository_url"].split("/repos/", 1)[1]
        if repo.split("/")[0].lower() == USERNAME or repo.lower() in DENYLIST:
            continue
        prs.append({
            "repo": repo, "number": item["number"], "title": item["title"],
            "merged": item["pull_request"].get("merged_at") or item["closed_at"],
            "url": item["html_url"],
        })
    return prs


def fetch_prs():
    items = []
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "evidence-cards"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    for page in itertools.count(1):
        url = ("https://api.github.com/search/issues?"
               f"q=author:{USERNAME}+is:pr+is:merged&per_page=100&page={page}")
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
        if payload.get("incomplete_results"):
            raise ValueError("GitHub returned incomplete search results")
        batch = payload["items"]
        items.extend(batch)
        if len(batch) < 100:
            return upstream_prs(items)


def repo_count(prs):
    return len({pr["repo"] for pr in prs})


def text(x, y, value, color, size=12, extra=""):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" {extra}>'
            f'{escape(str(value), quote=True)}</text>')


def card(title, height, theme, body, css=""):
    bg, fg, muted, border, accent, positive = theme
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="860" height="{height}" '
        f'viewBox="0 0 860 {height}" role="img" aria-label="{escape(title, quote=True)}">'
        f'<title>{escape(title)}</title><style>'
        f'text{{font-family:{FONT}}}.number{{font-family:{MONO}}}'
        '@keyframes fade{from{opacity:0}to{opacity:1}}'
        '@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}'
        f'{css}@media (prefers-reduced-motion: reduce)'
        '{.tile,.bar,.scroll{animation:none!important}}</style>'
        f'<rect x="0.5" y="0.5" width="859" height="{height - 1}" rx="12" '
        f'fill="{bg}" stroke="{border}"/>{body}</svg>\n'
    )


def render_evidence(prs, facts, theme):
    _, fg, muted, border, accent, _ = theme
    if len(facts["tiles"]) > 4:
        raise ValueError("facts.json holds more than 4 tiles")
    tiles = [(len(prs), f'{tile["label"]} in {repo_count(prs)} repositories')
             if tile.get("live") else (tile["value"], tile["label"])
             for tile in facts["tiles"]]
    body = ""
    for i, (value, label) in enumerate(tiles):
        x = 22 + 215 * i
        body += f'<g class="tile" style="animation:fade .7s {i * .1:.1f}s both">'
        body += text(x, 53, value, accent, 32, 'class="number"')
        for j, line in enumerate(textwrap.wrap(label, 29)):
            body += text(x, 77 + j * 14, line, fg, 11)
        body += '</g>'
    footer = (f'Checked {facts["checked"]}. Numbers come from the linked '
              'repositories and public APIs')
    body += text(22, 133, footer, muted, 10)
    return card("Evidence", 150, theme, body)


def render_ticker(prs, theme):
    _, fg, muted, border, accent, _ = theme
    count = f'{len(prs)} pull requests, {repo_count(prs)} repositories'
    body = text(22, 26, "Merged upstream", fg, 15)
    body += text(838, 26, count, muted, 11, 'text-anchor="end"')
    body += '<defs><clipPath id="chips"><rect y="36" width="860" height="70" '
    body += 'rx="12"/></clipPath></defs><g clip-path="url(#chips)">'
    # Classes keep the repeated chip attributes out of the file.
    css = (f'.c{{fill:none;stroke:{border}}}.l,.t{{font:11px {MONO}}}'
           f'.l{{fill:{accent}}}.t{{fill:{muted}}}')
    for index in range(2):
        row = ""
        x = 0
        for pr in prs[index::2]:
            label = f'{pr["repo"]} #{pr["number"]}'
            title = pr["title"]
            title = title[:43] + "…" if len(title) > 44 else title
            width = round(24 + 6.7 * (len(label) + len(title))) + 12
            row += f'<rect class="c" x="{x}" width="{width}" height="26" rx="13"/>'
            row += (f'<text class="l" x="{x + 12}" y="17">{escape(label)}</text>'
                    f'<text class="t" x="{x + 22 + 6.7 * len(label):.1f}" y="17">'
                    f'{escape(title, quote=True)}</text>')
            x += width + 12
        # Fill at least the viewport before looping seamlessly.
        period = max(x, 1)
        copies = max(1, (860 + period - 1) // period)
        span = period * copies
        strip = ''.join(f'<g transform="translate({n * period},0)">{row}</g>'
                        for n in range(copies))
        direction = "reverse" if index else "normal"
        css += f'@keyframes slide{index}{{to{{transform:translateX(-{span}px)}}}}'
        body += (f'<defs><g id="r{index}">{strip}</g></defs>'
                 f'<g transform="translate(0,{40 + index * 32})">'
                 f'<g class="scroll" style="animation:slide{index} {span // 35}s linear infinite '
                 f'{direction}"><use href="#r{index}"/><use href="#r{index}" x="{span}"/>'
                 '</g></g>')
    return card("Merged upstream", 112, theme, body + '</g>', css)


def winner(row):
    if row["mine"] == row["base"]:
        return "tie"
    mine_won = (row["mine"] > row["base"]) == row["higher_is_better"]
    return "mine won" if mine_won else "baseline won"


def format_value(value, unit=""):
    return format(Decimal(str(value)), "f") + unit


def render_results(results, theme):
    _, fg, muted, border, accent, positive = theme
    body = text(22, 29, results["title"], fg, 18)
    body += text(22, 50, results["subtitle"], muted, 11)
    for i, row in enumerate(results["rows"]):
        y = 82 + i * 80
        body += text(22, y, row["project"], fg, 13, 'font-weight="bold"')
        body += text(22, y + 17, row["metric"], muted, 11)
        for j, line in enumerate(textwrap.wrap(row["caveat"], 42)):
            body += text(22, y + 34 + j * 12, line, muted, 9)
        scale = max(row["mine"], row["base"])
        for j, (key, label, color) in enumerate([
            ("mine", "mine_label", accent), ("base", "base_label", muted)
        ]):
            width = float(row[key] / scale) * 230 if scale else 0
            by = y - 12 + j * 28
            body += (f'<rect class="bar" x="340" y="{by}" width="{width:.4f}" '
                     f'height="9" rx="3" fill="{color}" '
                     f'style="animation:grow .8s {i * .1:.1f}s both"/>')
            body += text(346 + width, by + 9,
                         format_value(row[key], row.get("unit", "")), fg, 10,
                         'class="number"')
            body += text(340, by + 21, row[label], muted, 9)
        result = winner(row)
        body += text(838, y + 12, result, positive if result == "mine won" else fg,
                     12, 'text-anchor="end"')
    return card("Honest results", 96 + 80 * len(results["rows"]), theme, body,
                '.bar{transform-box:fill-box;transform-origin:left}')


def read_json(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as source:
        return json.load(source, parse_float=Decimal)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args(argv)
    try:
        prs, facts, results = (read_json(name) for name in
                               ("prs.json", "facts.json", "results.json"))
        if args.fetch:
            refreshed = fetch_prs()
            if not refreshed:
                raise ValueError("refresh returned zero upstream PRs")
            if len(refreshed) < len(prs):
                raise ValueError(f"PR count dropped from {len(prs)} to {len(refreshed)}")
            prs = refreshed
        outputs = {}
        for name, theme in THEMES.items():
            outputs[f"evidence-{name}.svg"] = render_evidence(prs, facts, theme)
            outputs[f"ticker-{name}.svg"] = render_ticker(prs, theme)
            outputs[f"results-{name}.svg"] = render_results(results, theme)
    except Exception as error:
        # Do not echo exception text: remote errors could contain request credentials.
        detail = str(error) if isinstance(error, ValueError) else type(error).__name__
        print(f"Evidence generation failed: {detail}", file=sys.stderr)
        return 1
    if args.fetch:
        with open(os.path.join(DATA_DIR, "prs.json"), "w", encoding="utf-8") as target:
            json.dump(prs, target, indent=2)
            target.write("\n")
    os.makedirs(OUT_DIR, exist_ok=True)
    for filename, content in outputs.items():
        path = os.path.join(OUT_DIR, filename)
        with open(path, "w", encoding="utf-8") as target:
            target.write(content)
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
