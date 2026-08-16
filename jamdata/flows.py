"""参加者の出入りでジャムの規模を分解する。

投稿数は恒等式で分解できる。

    n(t) = 継続組 + 復帰組 + 新規組

継続組は前回も出した人、復帰組はもっと前に出していて戻ってきた人、新規組は
このシリーズに初めて出す人。「ジャムが縮んだ」を、どの流れが細ったのかまで
落とせる。

この分解から均衡規模が出る。継続率 R と毎回の新規流入 N が安定していれば、
規模は

    n* = N / (1 − R)

に収束する。152シリーズで検証すると絶対誤差の中央値は9%、86%が誤差20%以内
に収まる（復帰組を無視しているぶん系統的にやや低めに出る）。

この式が効くのは、規模の問題を2つの操作可能な量に分けてくれるからだ。
継続率31%・新規8人/回のジャムの均衡は12人前後で、これは衰退ではなく
そのジャムの平衡点にすぎない。大きくしたければ N を増やすか R を上げるしか
なく、どちらが効くかは 1/(1−R) が教えてくれる。

    python3 -m jamdata.flows --series "ebitengine" --out data/flows.csv
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict

csv.field_size_limit(10**9)

FIELDS = [
    "series_id",
    "edition_index",
    "year",
    "slug",
    "n",
    "returning",
    "reviving",
    "newcomers",
    "retention_rate",
    "revival_rate",
    "inflow_rate",
    "growth_ratio",
]


def build(editions_path, jam_pages_path, entries_path):
    slug_to_id = {}
    with open(jam_pages_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]

    authors = defaultdict(set)
    with open(entries_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["author_id"]:
                authors[r["jam_id"]].add(r["author_id"])

    by_series = defaultdict(list)
    with open(editions_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_series[r["series_id"]].append(r)

    rows = []
    for sid, eds in by_series.items():
        eds.sort(key=lambda r: r["ended_at"])
        seen, prev = set(), None
        for i, e in enumerate(eds):
            jid = slug_to_id.get(e["slug"])
            a = authors.get(jid)
            if not a:
                continue
            row = {
                "series_id": sid,
                "edition_index": i,
                "year": e["ended_at"][:4],
                "slug": e["slug"],
                "n": len(a),
            }
            if prev is None:
                # 初回は全員が新規で、比率は定義できない
                row.update(returning="", reviving="", newcomers=len(a),
                           retention_rate="", revival_rate="", inflow_rate="", growth_ratio="")
            else:
                ret, rev, new = a & prev, (a & seen) - prev, a - seen
                row.update(
                    returning=len(ret), reviving=len(rev), newcomers=len(new),
                    retention_rate=round(len(ret) / len(prev), 4),
                    revival_rate=round(len(rev) / len(prev), 4),
                    inflow_rate=round(len(new) / len(prev), 4),
                    growth_ratio=round(len(a) / len(prev), 4),
                )
            rows.append(row)
            seen |= a
            prev = a
    return rows


def equilibrium(rows, min_editions=5):
    """シリーズごとの継続率・新規流入と、そこから予測される均衡規模。"""
    by = defaultdict(list)
    for r in rows:
        by[r["series_id"]].append(r)

    out = []
    for sid, rs in by.items():
        rs.sort(key=lambda r: r["edition_index"])
        if len(rs) < min_editions:
            continue
        rr = [r["retention_rate"] for r in rs if r["retention_rate"] != ""]
        nn = [r["newcomers"] for r in rs if r["retention_rate"] != ""]
        if len(rr) < 3:
            continue
        R, N = statistics.median(rr), statistics.median(nn)
        if R >= 0.98:  # 継続率が1に張り付くと均衡が発散する
            continue
        obs = statistics.median([r["n"] for r in rs[1:]])
        pred = N / (1 - R)
        out.append({
            "series_id": sid, "editions": len(rs), "retention": round(R, 4),
            "inflow": round(N, 1), "predicted": round(pred, 1), "observed": obs,
            "error": round((pred - obs) / obs, 4) if obs else "",
            # 新規1人あたり均衡が何人増えるか。継続率が高いほど流入の価値が上がる
            "inflow_multiplier": round(1 / (1 - R), 2),
        })
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--out", default="data/flows.csv")
    ap.add_argument("--equilibrium-out", default="data/equilibrium.csv")
    ap.add_argument("--series", default="", help="この文字列を含む series_id だけ表示")
    args = ap.parse_args(argv)

    rows = build(args.editions, args.jam_pages, args.entries)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    eq = equilibrium(rows)
    with open(args.equilibrium_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eq[0].keys()))
        w.writeheader()
        w.writerows(eq)

    errs = [abs(e["error"]) for e in eq if e["error"] != ""]
    print(f"{len(rows)} エディションの流入出 -> {args.out}", file=sys.stderr)
    print(f"{len(eq)} シリーズの均衡モデル -> {args.equilibrium_out}", file=sys.stderr)
    if errs:
        print(f"  絶対誤差 中央値 {statistics.median(errs):.0%}、"
              f"20%以内 {sum(1 for e in errs if e <= 0.2)/len(errs):.0%}", file=sys.stderr)

    if args.series:
        sel = [r for r in rows if args.series.lower() in r["series_id"].lower()]
        if not sel:
            print(f"  '{args.series}' に一致するシリーズなし", file=sys.stderr)
            return
        print(f"\n{sel[0]['series_id']}", file=sys.stderr)
        print(f"  {'年':6}{'投稿':>6}{'継続':>6}{'復帰':>6}{'新規':>6}{'継続率':>9}{'流入率':>9}", file=sys.stderr)
        for r in sel:
            rr = f"{r['retention_rate']:.0%}" if r["retention_rate"] != "" else "-"
            ir = f"{r['inflow_rate']:.0%}" if r["inflow_rate"] != "" else "-"
            print(f"  {r['year']:6}{r['n']:>6}{str(r['returning']):>6}{str(r['reviving']):>6}"
                  f"{r['newcomers']:>6}{rr:>9}{ir:>9}", file=sys.stderr)
        e = next((x for x in eq if x["series_id"] == sel[0]["series_id"]), None)
        if e:
            print(f"\n  継続率 {e['retention']:.0%} / 新規 {e['inflow']:.0f}人 "
                  f"→ 均衡 n* = {e['predicted']:.0f}（実測 {e['observed']:.0f}）", file=sys.stderr)
            print(f"  新規1人増やすと均衡は {e['inflow_multiplier']:.2f}人 増える", file=sys.stderr)


if __name__ == "__main__":
    main()
