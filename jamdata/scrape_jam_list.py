"""Crawl itch.io's past-jam index into a jam-level table.

The listing cards already carry everything needed to build the jam-level
frame -- host accounts, end date, joined/submission counts, ranked flag --
so the whole population can be enumerated without touching individual jam
pages. Numeric jam ids (needed for entries.json) are resolved later, only
for the jams we actually analyse.

    python3 -m jamdata.scrape_jam_list --pages 420 --out data/jams.csv
"""

import argparse
import csv
import html
import os
import re
import sys

from .fetch import get

LIST_URL = "https://itch.io/jams/past?page={}"

# Each card starts with a jam_top_row; slicing on that boundary keeps the
# regexes below anchored inside a single jam.
CARD_SPLIT = re.compile(r'<div class="jam_top_row">')

RE_SLUG = re.compile(r'<h3[^>]*><a href="/jam/([^"]+)">(.*?)</a></h3>', re.S)
RE_HOST = re.compile(r'<div class="hosted_by meta_row">(.*?)</div>', re.S)
RE_HOST_LINK = re.compile(r'<a href="https?://([^."]+)\.itch\.io[^"]*">(.*?)</a>', re.S)
RE_END = re.compile(r'class="date_countdown">([0-9T:\-]+Z)</span>')
RE_JOINED = re.compile(r'<div class="stat"><span class="number">([\d,.]+k?)</span>\s*joined</div>')
RE_SUBS = re.compile(r'<span class="number">([\d,.]+k?)</span>\s*submissions?</a>')
RE_RANKED = re.compile(r'<div class="jam_ranked">')

FIELDS = [
    "slug",
    "title",
    "host_ids",
    "host_names",
    "ended_at",
    "joined",
    "joined_approx",
    "submissions",
    "submissions_approx",
    "ranked",
    "list_page",
]


def _text(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def _num(s):
    """Parse a card counter. itch abbreviates large values ("37k", "1.2k"),
    so anything with a k suffix is only accurate to ~2 significant digits.
    """
    s = s.replace(",", "")
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000), True
    return int(float(s)), False


def parse_page(body, page):
    """Yield one dict per jam card on a listing page."""
    for chunk in CARD_SPLIT.split(body)[1:]:
        m = RE_SLUG.search(chunk)
        if not m:
            continue
        slug, title = m.group(1), _text(m.group(2))

        hosts = []
        mh = RE_HOST.search(chunk)
        if mh:
            hosts = [(u, _text(n)) for u, n in RE_HOST_LINK.findall(mh.group(1))]

        end = RE_END.search(chunk)
        joined = RE_JOINED.search(chunk)
        subs = RE_SUBS.search(chunk)

        joined_n, joined_approx = _num(joined.group(1)) if joined else ("", False)
        subs_n, subs_approx = _num(subs.group(1)) if subs else (0, False)

        yield {
            "slug": slug,
            "title": title,
            "host_ids": "|".join(u for u, _ in hosts),
            "host_names": "|".join(n for _, n in hosts),
            "ended_at": end.group(1) if end else "",
            "joined": joined_n,
            "joined_approx": int(joined_approx),
            "submissions": subs_n,
            "submissions_approx": int(subs_approx),
            "ranked": int(bool(RE_RANKED.search(chunk))),
            "list_page": page,
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=420, help="max listing pages to crawl")
    ap.add_argument("--out", default="data/jams.csv")
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    seen = set()
    rows = []
    for page in range(1, args.pages + 1):
        body = get(LIST_URL.format(page))
        found = 0
        for row in parse_page(body, page):
            found += 1
            if row["slug"] in seen:
                continue
            seen.add(row["slug"])
            rows.append(row)
        if found == 0:
            print(f"page {page}: empty, stopping", file=sys.stderr)
            break
        if page % 20 == 0 or page == 1:
            print(f"page {page}: {found} cards, {len(rows)} unique jams", file=sys.stderr)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} jams -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
