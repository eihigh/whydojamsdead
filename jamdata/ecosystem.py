"""Where people come from and where they go: the venue-to-venue flow web.

Requires: pip install numpy pandas scipy scikit-learn

The death-centric modules treated each series alone. This one treats
the sampled frame as one ecosystem and follows people through it. Every
author's appearances, time-ordered, become edges:

    ENTRY -> V     the author's first appearance in the frame (debut)
    U -> V         consecutive appearances at different venues (move)
    V -> V         consecutive appearances at the same venue (stay)
    V -> EXIT      last appearance, if observable (earlier than
                   --horizon days before the snapshot)

Corridor strength is judged against an independence null: expected
moves U->V proportional to U's outgoing moves times V's incoming
moves. lift = observed / expected. A corridor needs --min-flow moves
to be reported at all.

Subcommands:

  flows -- ecosystem totals (stay/move/exit split), the strongest
           corridors by lift, gateways (debut volume and share),
           terminals (exit share), and net exporters/importers of
           moving authors.
  cases -- named venues: their top feeders and destinations with
           lifts, and their stay/move/exit split.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from .models import _author_frame


EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
    "trijam",
]


def build_edges(args):
    df = _author_frame(args)[["aid", "sid", "t"]].sort_values(["aid", "t"])
    snapshot = df["t"].max()
    df["prev"] = df.groupby("aid")["sid"].shift()
    df["nxt"] = df.groupby("aid")["sid"].shift(-1)
    df["debut"] = df["prev"].isna()
    df["observable"] = df["t"] <= snapshot - pd.Timedelta(days=args.horizon)
    return df


def flow_tables(df):
    moves = df[df["prev"].notna() & (df["prev"] != df["sid"])]
    flow = (moves.groupby(["prev", "sid"]).size().rename("n")
            .reset_index().rename(columns={"prev": "src", "sid": "dst"}))
    out_tot = flow.groupby("src")["n"].sum()
    in_tot = flow.groupby("dst")["n"].sum()
    total = flow["n"].sum()
    flow["exp"] = (out_tot.reindex(flow["src"]).to_numpy()
                   * in_tot.reindex(flow["dst"]).to_numpy()) / total
    flow["lift"] = flow["n"] / flow["exp"]
    return flow, out_tot, in_tot


def venue_stats(df):
    per = pd.DataFrame(index=sorted(df["sid"].unique()))
    per["arrivals"] = df.groupby("sid").size()
    per["debut_share"] = df.groupby("sid")["debut"].mean()
    obs = df[df["observable"]]
    nxt = obs.assign(
        kind=np.where(obs["nxt"].isna(), "exit",
                      np.where(obs["nxt"] == obs["sid"], "stay", "move")))
    k = nxt.groupby(["sid", "kind"]).size().unstack(fill_value=0)
    for c in ("stay", "move", "exit"):
        if c not in k:
            k[c] = 0
    tot = k.sum(axis=1)
    for c in ("stay", "move", "exit"):
        per[c + "_share"] = (k[c] / tot).reindex(per.index)
    per["n_obs"] = tot.reindex(per.index).fillna(0)
    return per


def cmd_flows(args):
    df = build_edges(args)
    print(f"appearances: {len(df):,} by {df.aid.nunique():,} authors; "
          f"debuts {df['debut'].mean():.0%}")
    obs = df[df["observable"]]
    kinds = np.where(obs["nxt"].isna(), "exit",
                     np.where(obs["nxt"] == obs["sid"], "stay", "move"))
    vc = pd.Series(kinds).value_counts(normalize=True)
    print("after an observable appearance: "
          + ", ".join(f"{k} {vc.get(k, 0):.0%}" for k in ("stay", "move", "exit")))

    flow, out_tot, in_tot = flow_tables(df)
    big = flow[flow["n"] >= args.min_flow].sort_values("lift", ascending=False)
    print(f"\nstrongest corridors (>= {args.min_flow} moves, lift vs "
          f"independence):")
    for _, r in big.head(12).iterrows():
        print(f"  lift {r['lift']:5.1f}  n={r['n']:<5.0f} "
              f"{r['src'].split('::', 1)[1][:24]:<25} -> "
              f"{r['dst'].split('::', 1)[1][:24]}")

    per = venue_stats(df)
    per = per[per["arrivals"] >= 300]
    print(f"\ngateways (venues >= 300 appearances, by debut volume):")
    gw = (per["debut_share"] * per["arrivals"]).sort_values(ascending=False)
    for sid in gw.head(8).index:
        r = per.loc[sid]
        print(f"  debuts {r['debut_share'] * r['arrivals']:6.0f} "
              f"({r['debut_share']:.0%} of {r['arrivals']:.0f})  "
              f"{sid.split('::', 1)[1][:36]}")

    print(f"\nterminals (highest exit share after an observable appearance):")
    for sid in per[per.n_obs >= 200]["exit_share"].sort_values(
            ascending=False).head(8).index:
        r = per.loc[sid]
        print(f"  exit {r['exit_share']:.0%}  stay {r['stay_share']:.0%}  "
              f"{sid.split('::', 1)[1][:36]}")

    net = (in_tot.sub(out_tot, fill_value=0)
           / in_tot.add(out_tot, fill_value=0)).dropna()
    vol = in_tot.add(out_tot, fill_value=0)
    net = net[vol >= 200]
    print(f"\nnet movers balance (venues with >= 200 moves; +1 = pure "
          f"importer of experienced authors, -1 = pure exporter):")
    ranked = net.sort_values()
    for sid in list(ranked.head(5).index) + list(ranked.tail(5).index):
        print(f"  {net[sid]:+.2f}  (in {in_tot.get(sid, 0):.0f} / out "
              f"{out_tot.get(sid, 0):.0f})  {sid.split('::', 1)[1][:36]}")


def cmd_cases(args):
    df = build_edges(args)
    flow, out_tot, in_tot = flow_tables(df)
    per = venue_stats(df)

    for frag in EXEMPLARS:
        hits = [s for s in per.index if frag in s]
        if not hits:
            continue
        sid = max(hits, key=lambda s: per.loc[s, "arrivals"])
        r = per.loc[sid]
        print(f"\n{sid}")
        print(f"  arrivals {r['arrivals']:.0f} (debut {r['debut_share']:.0%})  "
              f"next: stay {r['stay_share']:.0%} / move {r['move_share']:.0%} "
              f"/ exit {r['exit_share']:.0%}")
        fin = flow[flow["dst"] == sid].nlargest(4, "n")
        fout = flow[flow["src"] == sid].nlargest(4, "n")
        if len(fin):
            print("  fed by: " + "; ".join(
                f"{x['src'].split('::', 1)[1][:22]} (n={x['n']:.0f}, "
                f"lift {x['lift']:.1f})" for _, x in fin.iterrows()))
        if len(fout):
            print("  sends to: " + "; ".join(
                f"{x['dst'].split('::', 1)[1][:22]} (n={x['n']:.0f}, "
                f"lift {x['lift']:.1f})" for _, x in fout.iterrows()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["flows", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-flow", type=int, default=20)
    args = ap.parse_args(argv)
    return {"flows": cmd_flows, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
