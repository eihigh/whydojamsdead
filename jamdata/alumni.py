"""Gateway accounting: who benefits from the venues that recruit?

Requires: pip install numpy pandas scipy scikit-learn statsmodels

The strategy space found a region that recruits ecosystem debuts,
exports its movers, and dies young (the leaky gateways). If those
venues are schools, their product is careers that happen elsewhere.
This module does the accounting.

Every author is assigned to their debut venue (first appearance in the
frame). Their career value is standardized to a fixed window so eras
compare: appearances within --window days of debut (default 730), for
debuts at least that far before the snapshot. Value splits into

    kept      subsequent appearances at the debut venue
    exported  subsequent appearances anywhere else

Per venue: debuts, one-shot share (no appearance after the debut
within the window), yield (mean subsequent appearances per debut),
keep share, and top export destinations judged by lift against the
export market (a destination's share of ALL exported appearances).
Venues carry their strategy-space cluster where available.

Subcommands:

  account -- per-strategy-class aggregation and the extreme venues:
             the true schools (high yield, low keep) and the keepers.
  cases   -- named venues: their cohort's fate and top beneficiaries.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import ecosystem, strategies


EXEMPLARS = [
    "gmtk::gmtk game jam", "aquaxv::brackeys game jam", "godot wild",
    "zahranworrell::mini jam", "trijam::trijam", "pirate software",
    "community game jam", "beginners circle", "zenojam", "8bitstoinfinity",
    "caveware::scream jam", "gamedev tv",
]


def build_accounts(args):
    df = ecosystem.build_edges(args)[["aid", "sid", "t"]]
    df = df.drop_duplicates(["aid", "sid", "t"]).sort_values(["aid", "t"])
    snapshot = df["t"].max()
    w = pd.Timedelta(days=args.window)

    debut = df.groupby("aid").first().rename(
        columns={"sid": "origin", "t": "t0"})
    debut = debut[debut["t0"] <= snapshot - w]

    later = df.join(debut, on="aid", how="inner")
    later = later[(later["t"] > later["t0"]) & (later["t"] <= later["t0"] + w)]
    later["kept"] = later["sid"] == later["origin"]

    per = pd.DataFrame(index=debut["origin"].value_counts().index)
    per["debuts"] = debut["origin"].value_counts()
    sub = later.groupby("origin")
    per["apps"] = sub.size()
    per["kept"] = sub["kept"].sum()
    per = per.fillna(0)
    per["exported"] = per["apps"] - per["kept"]
    active = later.groupby("aid").size()
    debut["survived"] = debut.index.isin(active.index)
    per["oneshot"] = 1 - debut.groupby("origin")["survived"].mean()
    per["yield"] = per["apps"] / per["debuts"]
    per["keep_share"] = np.where(per["apps"] > 0, per["kept"] / per["apps"], 0)

    exports = later[~later["kept"]]
    market = exports["sid"].value_counts(normalize=True)
    return per, exports, market, debut


def strategy_labels(args):
    sp = strategies.build_space(args)
    lab, *_ = strategies.cluster(sp)
    return pd.Series(lab, index=sp.index, name="cluster")


def cmd_account(args):
    per, exports, market, debut = build_accounts(args)
    per = per[per["debuts"] >= args.min_debuts]
    print(f"venues with >= {args.min_debuts} windowed debuts: {len(per)}; "
          f"cohort authors {per['debuts'].sum():,.0f}")
    print(f"ecosystem-wide: one-shot {1 - debut['survived'].mean():.0%}, "
          f"mean {args.window}d yield "
          f"{per['apps'].sum() / per['debuts'].sum():.2f} apps/debut")

    lab = strategy_labels(args)
    per = per.join(lab, how="left")
    print("\nby strategy class (from jamdata.strategies; medians):")
    print(f"  {'class':>5} {'venues':>6} {'debuts':>7} {'oneshot':>8} "
          f"{'yield':>6} {'keep':>5}")
    for c, g in per.dropna(subset=["cluster"]).groupby("cluster"):
        print(f"  c{c:<4.0f} {len(g):>6} {g['debuts'].sum():>7.0f} "
              f"{g['oneshot'].median():>8.0%} {g['yield'].median():>6.2f} "
              f"{g['keep_share'].median():>5.0%}")

    big = per[per["debuts"] >= 300]
    print("\ntrue schools (>= 300 debuts, highest yield with keep < 25%):")
    schools = big[big["keep_share"] < 0.25].nlargest(6, "yield")
    for sid, r in schools.iterrows():
        print(f"  yield {r['yield']:.2f}  keep {r['keep_share']:>4.0%}  "
              f"oneshot {r['oneshot']:.0%}  debuts {r['debuts']:>6.0f}  "
              f"{sid.split('::', 1)[1][:34]}")
    print("\nkeepers (>= 300 debuts, highest keep share):")
    for sid, r in big.nlargest(6, "keep_share").iterrows():
        print(f"  keep {r['keep_share']:>4.0%}  yield {r['yield']:.2f}  "
              f"oneshot {r['oneshot']:.0%}  debuts {r['debuts']:>6.0f}  "
              f"{sid.split('::', 1)[1][:34]}")
    print("\nturnstiles (>= 300 debuts, highest one-shot share):")
    for sid, r in big.nlargest(6, "oneshot").iterrows():
        print(f"  oneshot {r['oneshot']:.0%}  yield {r['yield']:.2f}  "
              f"keep {r['keep_share']:>4.0%}  debuts {r['debuts']:>6.0f}  "
              f"{sid.split('::', 1)[1][:34]}")


def cmd_cases(args):
    per, exports, market, _ = build_accounts(args)

    for frag in EXEMPLARS:
        hits = [s for s in per.index if frag in s]
        if not hits:
            continue
        sid = max(hits, key=lambda s: per.loc[s, "debuts"])
        r = per.loc[sid]
        print(f"\n{sid}")
        print(f"  debuts {r['debuts']:.0f}  oneshot {r['oneshot']:.0%}  "
              f"yield {r['yield']:.2f}  kept {r['kept']:.0f} / exported "
              f"{r['exported']:.0f} (keep {r['keep_share']:.0%})")
        ex = exports[exports["origin"] == sid]["sid"].value_counts()
        if len(ex):
            share = ex / ex.sum()
            top = share.head(4)
            print("  alumni went to: " + "; ".join(
                f"{s.split('::', 1)[1][:22]} ({share[s]:.0%}, lift "
                f"{share[s] / market.get(s, 1e-9):.1f})" for s in top.index))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["account", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--window", type=int, default=730)
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-first", type=int, default=50)
    ap.add_argument("--min-arrivals", type=int, default=150)
    ap.add_argument("--min-debuts", type=int, default=100)
    args = ap.parse_args(argv)
    return {"account": cmd_account, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
