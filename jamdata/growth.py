"""成長するジャムは何が違うのか。

「死ぬか」を問うと、右打ち切り・主催者の撤退・そもそも反復意図がない単発、
という三つの問題が同時にのしかかる。「どれだけ伸びたか」なら連続量として
全シリーズを使えて、打ち切りの影響も小さい。

成長の定義には注意が要る。itch のジャム自体が年々大きくなっていて（投稿数の
中央値は 2014年の15件から2020年代の約60件へ）、素の投稿数の増加はプラット
フォームの拡大を測っているだけになる。そこで各エディションを

    size_ratio = 投稿数 / その年に終了した全ジャムの投稿数中央値

に変換し、シリーズ前半と後半の中央値の比の対数を成長とする。プラット
フォーム全体と一緒に大きくなったシリーズの成長はゼロになる。

    python3 -m jamdata.growth --out data/growth.csv
"""

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)

FIELDS = [
    "series_id",
    "status",
    "n_editions",
    "growth",
    "early_size_ratio",
    "late_size_ratio",
    "median_submissions",
    "cohort_ratio",
    "closure",
    "gini",
    "zero_share",
    "median_gap_days",
    "gap_cv",
    "voting_days",
    "ranked_share",
    "n_hosts",
    "retention",
    "newcomer_share",
]


def _f(x, d=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    ap.add_argument("--series", default="data/series.csv")
    ap.add_argument("--panel", default="data/panel.csv")
    ap.add_argument("--jams", default="data/jams.csv")
    ap.add_argument("--out", default="data/growth.csv")
    ap.add_argument("--min-editions", type=int, default=4)
    args = ap.parse_args(argv)

    # プラットフォーム側の基準線: その年に終了したジャムの投稿数中央値。
    year_median = defaultdict(list)
    with open(args.jams, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = _f(r["submissions"], 0)
            if r["ended_at"] and n and n >= 1:
                year_median[r["ended_at"][:4]].append(n)
    year_median = {y: statistics.median(v) for y, v in year_median.items() if len(v) >= 20}

    status = {}
    with open(args.series, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            status[r["series_id"]] = r

    by_series = defaultdict(list)
    with open(args.metrics, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["series_id"] and r["has_voting"] == "1":
                by_series[r["series_id"]].append(r)

    # パネルから、シリーズごとの定着率と新規率。
    ret = defaultdict(lambda: [0, 0])
    new = defaultdict(lambda: [0, 0])
    try:
        with open(args.panel, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sid = r["series_id"]
                ret[sid][0] += int(r["returned_next"])
                ret[sid][1] += 1
                new[sid][0] += int(r["is_newcomer"])
                new[sid][1] += 1
    except FileNotFoundError:
        print("panel.csv がないので retention/newcomer は空になります", file=sys.stderr)

    rows = []
    for sid, eds in by_series.items():
        if len(eds) < args.min_editions:
            continue
        eds.sort(key=lambda r: r["ended_at"])

        sr = []
        for e in eds:
            m = year_median.get(str(e["year"]))
            n = _f(e["n_entries"], 0)
            if m and n:
                sr.append(n / m)
        if len(sr) < args.min_editions:
            continue

        h = len(sr) // 2
        early, late = statistics.median(sr[:h]), statistics.median(sr[h:])
        if early <= 0 or late <= 0:
            continue

        gaps = []
        prev = None
        for e in eds:
            d = e["ended_at"][:10]
            if prev:
                try:
                    import datetime as dt

                    a = dt.date.fromisoformat(prev)
                    b = dt.date.fromisoformat(d)
                    gaps.append((b - a).days)
                except ValueError:
                    pass
            prev = d

        def med(k):
            v = [_f(e[k]) for e in eds if _f(e[k]) is not None]
            return round(statistics.median(v), 4) if v else ""

        r_hit, r_n = ret.get(sid, [0, 0])
        n_hit, n_n = new.get(sid, [0, 0])
        s = status.get(sid, {})

        rows.append(
            {
                "series_id": sid,
                "status": s.get("status", ""),
                "n_editions": len(eds),
                # 対数比: +0.69 で倍、-0.69 で半分。
                "growth": round(math.log(late / early), 4),
                "early_size_ratio": round(early, 3),
                "late_size_ratio": round(late, 3),
                "median_submissions": med("n_entries"),
                "cohort_ratio": med("cohort_ratio"),
                "closure": med("closure"),
                "gini": med("gini"),
                "zero_share": med("zero_share"),
                "median_gap_days": round(statistics.median(gaps), 1) if gaps else "",
                # 開催間隔のばらつき。不規則な運営が伸びを妨げるかを見る。
                "gap_cv": (
                    round(statistics.pstdev(gaps) / statistics.mean(gaps), 3)
                    if len(gaps) > 1 and statistics.mean(gaps) > 0
                    else ""
                ),
                "voting_days": med("voting_days"),
                "ranked_share": med("ranked"),
                "n_hosts": len(s.get("host_ids", "").split("|")) if s.get("host_ids") else "",
                "retention": round(r_hit / r_n, 4) if r_n >= 30 else "",
                "newcomer_share": round(n_hit / n_n, 4) if n_n >= 30 else "",
            }
        )

    rows.sort(key=lambda r: -r["growth"])
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} シリーズの成長を算出 -> {args.out}", file=sys.stderr)
    g = [r["growth"] for r in rows]
    print(f"  成長 中央値 {statistics.median(g):+.3f}  伸びた {sum(1 for x in g if x>0)/len(g):.0%}", file=sys.stderr)


if __name__ == "__main__":
    main()
