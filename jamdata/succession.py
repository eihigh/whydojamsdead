"""Succession census: when a venue dies, does anything inherit its crowd?

Requires: pip install numpy pandas scipy scikit-learn statsmodels

The alumni accounting stumbled on reincarnation (scream jam's crowd
resurfacing at a new host's scream jam). This module makes it a
census. For every dead venue D with an observable diaspora:

    window   the 730 days after D's final edition
    own      appearances in the window by D's former entrants,
             excluding D itself
    market   ALL appearances in the window (anyone, any venue but D)
    lift(S)  D-authors' share at venue S / S's market share

S is a SUCCESSOR of D if it takes >= --min-take of the diaspora's
appearances at lift >= --min-lift. The best successor is classified:

    continuation   same host account (series_id prefix)
    revival        different host, but title token overlap with D or
                   founded within 90 days of D's death or later
    absorber       an unrelated existing venue at successor-level lift
    dispersed      no venue qualifies -- the crowd melts into the pool

Subcommands:

  census -- counts by class, and how much of a diaspora the best
            successor typically captures.
  cases  -- the successions ranked by lift, with annotations.
"""

import argparse
import re
import sys

import numpy as np
import pandas as pd

from . import ecosystem


STOP = {"jam", "game", "games", "the", "a", "of", "s", "gamejam", "st",
        "nd", "rd", "th", "2", "3", "4"}


def tokens(sid):
    t = re.split(r"[^a-z0-9]+", sid.split("::", 1)[1].lower())
    return {w for w in t if w and w not in STOP}


def build(args):
    df = ecosystem.build_edges(args)[["aid", "sid", "t"]]
    df = df.drop_duplicates().sort_values("t")
    growth = pd.read_csv(args.growth)
    dead = growth[growth["status"] == "dead"]["series_id"]
    last = df.groupby("sid")["t"].max()
    first = df.groupby("sid")["t"].min()
    host = pd.Series({s: s.split("::")[0] for s in df["sid"].unique()})
    return df, list(dead[dead.isin(df["sid"])]), first, last, host


def successors(args):
    df, dead, first, last, host = build(args)
    w = pd.Timedelta(days=args.window)
    out = []
    for d in dead:
        T = last[d]
        authors = set(df.loc[df["sid"] == d, "aid"])
        win = df[(df["t"] > T) & (df["t"] <= T + w) & (df["sid"] != d)]
        own = win[win["aid"].isin(authors)]
        if len(own) < args.min_diaspora:
            continue
        mkt = win["sid"].value_counts(normalize=True)
        cnt = own["sid"].value_counts()
        share = cnt / cnt.sum()
        cand = pd.DataFrame({"n": cnt, "share": share,
                             "lift": share / mkt.reindex(cnt.index)})
        cand = cand[(cand["n"] >= args.min_take) &
                    (cand["lift"] >= args.min_lift)]
        best_cls, best = "dispersed", None
        if len(cand):
            cand = cand.sort_values("lift", ascending=False)
            s = cand.index[0]
            overlap = len(tokens(d) & tokens(s)) / max(
                1, len(tokens(d) | tokens(s)))
            new = first[s] >= T - pd.Timedelta(days=90)
            if host[s] == host[d]:
                best_cls = "continuation"
            elif overlap >= 0.25 or (new and overlap > 0):
                best_cls = "revival"
            else:
                best_cls = "absorber"
            best = dict(succ=s, n=cand["n"].iloc[0],
                        share=cand["share"].iloc[0],
                        lift=cand["lift"].iloc[0],
                        overlap=overlap, new=bool(new))
        out.append(dict(dead=d, diaspora=len(own), cls=best_cls,
                        **(best or {})))
    return pd.DataFrame(out)


def cmd_census(args):
    res = successors(args)
    print(f"dead venues with >= {args.min_diaspora} post-death diaspora "
          f"appearances ({args.window}d window): {len(res)}")
    print(f"successor rule: takes >= {args.min_take} appearances at "
          f"lift >= {args.min_lift}\n")
    vc = res["cls"].value_counts()
    for c in ("continuation", "revival", "absorber", "dispersed"):
        n = vc.get(c, 0)
        sub = res[res["cls"] == c]
        cap = (f", median capture {sub['share'].median():.0%} of diaspora"
               if c != "dispersed" and n else "")
        print(f"  {c:<13} {n:>3} ({n / len(res):.0%}){cap}")
    inh = res[res["cls"] != "dispersed"]
    print(f"\nany successor: {len(inh)} of {len(res)} deaths "
          f"({len(inh) / len(res):.0%}); median successor lift "
          f"{inh['lift'].median():.1f}")


def cmd_cases(args):
    res = successors(args)
    inh = res[res["cls"] != "dispersed"].sort_values("lift", ascending=False)
    print("successions ranked by lift (capture = share of the diaspora's "
          "appearances):\n")
    for _, r in inh.head(14).iterrows():
        flags = []
        if r["new"]:
            flags.append("founded post-death")
        if r["overlap"] >= 0.25:
            flags.append(f"title overlap {r['overlap']:.0%}")
        fl = f"  [{', '.join(flags)}]" if flags else ""
        print(f"  lift {r['lift']:6.1f}  capture {r['share']:4.0%} "
              f"(n={r['n']:.0f}/{r['diaspora']:.0f})  {r['cls']:<12} "
              f"{r['dead'].split('::', 1)[1][:26]:<27} -> "
              f"{r['succ'].split('::', 1)[1][:26]}{fl}")

    disp = res[res["cls"] == "dispersed"].nlargest(5, "diaspora")
    print("\nlargest dispersals (no successor qualified):")
    for _, r in disp.iterrows():
        print(f"  diaspora {r['diaspora']:.0f}  "
              f"{r['dead'].split('::', 1)[1][:40]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["census", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--window", type=int, default=730)
    ap.add_argument("--min-diaspora", type=int, default=30)
    ap.add_argument("--min-take", type=int, default=10)
    ap.add_argument("--min-lift", type=float, default=5.0)
    args = ap.parse_args(argv)
    return {"census": cmd_census, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
