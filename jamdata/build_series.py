"""Group jam editions into series and mark which series are dead.

A "series" is one host (or host set) running the same jam repeatedly:
GMTK Game Jam 2020..2025, Brackeys 4..15. The grouping key is the host
account set plus the jam title with edition markers stripped.

Death is not observable, only inferred. A series is called dead when the
time since its last edition exceeds `--k` times its own median inter-edition
gap, and no future edition is announced. Everything else is right-censored:
alive as of the snapshot, with no claim about the future. Series with fewer
than 3 editions have no estimable gap and are reported separately rather
than silently dropped.

    python3 -m jamdata.build_series --jams data/jams.csv --out data/series.csv \
        --editions-out data/editions.csv
"""

import argparse
import csv
import datetime as dt
import re
import statistics
import sys
from collections import defaultdict

# Edition markers to strip from titles. Order matters: the specific
# patterns run before the bare trailing-number rule.
STRIP_PATTERNS = [
    r"\b(19|20)\d{2}\b",  # years
    r"#\s*\d+",  # "#3"
    r"\b(vol|volume|no|nr|part|episode|ep|edition|round|season|week|day)\.?\s*\d+\b",
    r"\b\d+(st|nd|rd|th)\b",  # ordinals
    r"\bthe\b",
    r"\b[ivx]{1,5}\b",  # roman numerals (may over-strip a stray "i"/"x"; the guard below catches the damage)
]
RE_STRIP = re.compile("|".join(STRIP_PATTERNS), re.I)
RE_TRAILING_NUM = re.compile(r"[\s\-_#]*\d+\s*$")
RE_NONWORD = re.compile(r"[^a-z0-9]+")
# "Mini Jam 100: Space", "Trijam #250 - The 3 hour game jam": the edition's
# theme lives after the separator and differs every time, so it must go
# before anything else or every edition becomes its own series.
RE_SUBTITLE = re.compile(r"\s*(?::|\s[-–—]\s).*$")
# Titles that carry no identity once edition markers are gone. Merging on
# these would collapse unrelated jams into one series.
GENERIC = {"", "jam", "game jam", "game", "gamejam", "games", "challenge", "game jams"}


def normalize_title(title):
    t = RE_SUBTITLE.sub("", title.lower())
    t = RE_STRIP.sub(" ", t)
    t = RE_TRAILING_NUM.sub("", t)
    t = re.sub(r"\s+", " ", RE_NONWORD.sub(" ", t)).strip()
    if t in GENERIC:
        # Fall back to the full title: a false split is recoverable, a false
        # merge silently invents series that never existed.
        t = re.sub(r"\s+", " ", RE_NONWORD.sub(" ", title.lower())).strip()
    return t


def parse_ts(s):
    if not s:
        return None
    try:
        return dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return None


class _DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def group_editions(jams):
    """Group jam editions into series.

    Keying on the exact host string is wrong: co-hosts get added, dropped and
    reordered between editions, which shatters long-running series (Trijam
    into three, Brackeys into one-offs) and manufactures fake deaths. Instead,
    within each normalized title, editions are unioned when they share at
    least one host account -- so a series survives its co-host list changing,
    while two unrelated hosts running a jam of the same generic name stay
    apart.
    """
    by_title = defaultdict(list)
    for idx, j in enumerate(jams):
        by_title[normalize_title(j["title"])].append(idx)

    dsu = _DSU()
    for _, idxs in by_title.items():
        first_by_host = {}
        for i in idxs:
            dsu.find(i)
            for h in jams[i]["host_ids"].split("|"):
                if not h:
                    continue
                if h in first_by_host:
                    dsu.union(first_by_host[h], i)
                else:
                    first_by_host[h] = i
    return dsu


def build(jams, snapshot, k, min_editions):
    jams = [j for j in jams if parse_ts(j["ended_at"]) is not None]
    dsu = group_editions(jams)

    groups = defaultdict(list)
    for i, j in enumerate(jams):
        groups[dsu.find(i)].append({**j, "ended": parse_ts(j["ended_at"])})

    # Host -> every jam they ever ended, so a dead series can be checked
    # against whether its organiser kept running other jams. This is the
    # cheap discriminator between "the jam died" and "the organiser left",
    # and it needs no extra requests.
    host_jams = defaultdict(list)
    for i, j in enumerate(jams):
        for h in j["host_ids"].split("|"):
            if h:
                host_jams[h].append((parse_ts(j["ended_at"]), dsu.find(i)))

    series, editions = [], []
    for root, eds in groups.items():
        eds.sort(key=lambda e: e["ended"])
        norm = normalize_title(eds[-1]["title"])
        # Name the series after the host who appears in the most editions,
        # so the id stays stable as co-hosts come and go.
        host_freq = defaultdict(int)
        for e in eds:
            for h in set(e["host_ids"].split("|")):
                if h:
                    host_freq[h] += 1
        hosts = "|".join(sorted(host_freq, key=lambda h: (-host_freq[h], h))[:1]) or "?"
        all_hosts = "|".join(sorted(host_freq))
        series_id = f"{hosts}::{norm}"
        gaps = [(b["ended"] - a["ended"]).days for a, b in zip(eds, eds[1:])]

        for i, e in enumerate(eds):
            editions.append(
                {
                    "series_id": series_id,
                    "edition_index": i,
                    "slug": e["slug"],
                    "title": e["title"],
                    "ended_at": e["ended_at"],
                    "submissions": e["submissions"],
                    "joined": e["joined"],
                    "ranked": e["ranked"],
                    "gap_days_to_next": gaps[i] if i < len(gaps) else "",
                }
            )

        last = eds[-1]["ended"]
        silence = (snapshot - last).days
        median_gap = statistics.median(gaps) if gaps else ""
        # A jam whose page still lists a future end date has not happened yet;
        # its series is alive by construction.
        has_future = any(e["ended"] > snapshot for e in eds)

        if has_future:
            status = "alive_scheduled"
        elif not gaps or len(eds) < min_editions:
            status = "insufficient_history"
        elif silence > k * median_gap:
            status = "dead"
        else:
            status = "censored"

        # Did any host of this series run a *different* jam after this one
        # ended? If yes, the organiser did not disappear -- this specific
        # jam was dropped.
        other_after, host_last = 0, None
        for h in host_freq:
            for ended_at, other_root in host_jams.get(h, []):
                if host_last is None or ended_at > host_last:
                    host_last = ended_at
                if other_root != root and ended_at > last:
                    other_after += 1

        series.append(
            {
                "series_id": series_id,
                "host_ids": all_hosts,
                "norm_title": norm,
                "n_editions": len(eds),
                "first_ended": eds[0]["ended_at"],
                "last_ended": eds[-1]["ended_at"],
                "median_gap_days": median_gap,
                "silence_days": silence,
                "silence_over_gap": round(silence / median_gap, 3) if median_gap else "",
                "total_submissions": sum(int(e["submissions"] or 0) for e in eds),
                "last_submissions": eds[-1]["submissions"],
                "host_other_jams_after": other_after,
                "host_silence_days": (snapshot - host_last).days if host_last else "",
                "status": status,
            }
        )

    return series, editions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--out", default="data/series.csv")
    ap.add_argument("--editions-out", default="data/editions.csv")
    ap.add_argument("--k", type=float, default=2.0, help="dead if silence > k * median gap")
    ap.add_argument("--min-editions", type=int, default=3)
    ap.add_argument("--snapshot", default="", help="YYYY-MM-DD; defaults to today (UTC)")
    args = ap.parse_args(argv)

    snapshot = (
        dt.datetime.strptime(args.snapshot, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
        if args.snapshot
        else dt.datetime.now(dt.timezone.utc)
    )

    with open(args.jams, encoding="utf-8") as f:
        jams = list(csv.DictReader(f))

    series, editions = build(jams, snapshot, args.k, args.min_editions)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(series[0].keys()))
        w.writeheader()
        w.writerows(series)
    with open(args.editions_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(editions[0].keys()))
        w.writeheader()
        w.writerows(editions)

    counts = defaultdict(int)
    for s in series:
        counts[s["status"]] += 1
    multi = [s for s in series if s["n_editions"] >= args.min_editions]
    print(f"{len(jams)} jams -> {len(series)} series ({len(multi)} with >={args.min_editions} editions)", file=sys.stderr)
    for k_, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k_}: {v}", file=sys.stderr)


if __name__ == "__main__":
    main()
