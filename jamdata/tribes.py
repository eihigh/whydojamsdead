"""Tribes of the ecosystem: corridor communities and their demographics.

Requires: pip install numpy pandas scipy scikit-learn statsmodels networkx

The corridor analysis found identity roads. This module asks whether
the roads partition the ecosystem into tribes, and whether each tribe
demographically sustains itself.

Graph: venues as nodes, undirected edge weight = moves both ways.
Louvain community detection (networkx); modularity's null model is the
configuration model, so communities form where flow exceeds what the
venues' sheer sizes predict -- the same logic as the corridor lift.

Per tribe:

    internal   share of its members' moves that stay inside the tribe
               (self-containment)
    debut      share of arrivals that are ecosystem debuts (fresh blood)
    exit       share of observable next-steps that leave the frame
    pop        distinct authors seen at tribe venues
    late/early appearances per year in 2023-2026 vs 2019-2022
               (demographic trend, platform-shared era split)
    alive      share of its venues judged alive, where growth.csv knows

Subcommands:

  detect -- partition and per-tribe demographic table.
  cases  -- where the named niches landed, with tribe rosters.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import ecosystem


PROBES = {
    "touhou": "touhou fan game jam",
    "composing": "ost composing jam",
    "horror": "caveware::scream jam",
    "ukrainian vn": "ukrainian visual novel",
    "foss/roguelike": "7drl",
    "godot": "godot wild jam",
    "pool giants": "gmtk game jam",
    "vn": "spooktober",
}


def detect(args):
    import networkx as nx

    edges = ecosystem.build_edges(args)
    flow, out_tot, in_tot = ecosystem.flow_tables(edges)
    und = {}
    for _, r in flow.iterrows():
        a, b = sorted((r["src"], r["dst"]))
        und[(a, b)] = und.get((a, b), 0) + r["n"]
    G = nx.Graph()
    for (a, b), n in und.items():
        if n >= args.min_edge:
            G.add_edge(a, b, weight=n)
    comms = nx.community.louvain_communities(G, weight="weight", seed=0)
    comms = [c for c in comms if len(c) >= 3]
    mod = nx.community.modularity(
        G, comms + [{n} for n in G.nodes
                    if not any(n in c for c in comms)], weight="weight")
    return edges, flow, G, sorted(comms, key=len, reverse=True), mod


def tribe_stats(edges, flow, comms, args):
    growth = pd.read_csv(args.growth).set_index("series_id")["status"]
    per = ecosystem.venue_stats(edges)
    edges = edges.copy()
    edges["year"] = [t.year for t in edges["t"]]

    rows = []
    for i, c in enumerate(comms):
        sub = edges[edges["sid"].isin(c)]
        inflow = flow[flow["dst"].isin(c)]
        outflow = flow[flow["src"].isin(c)]
        internal = flow[flow["src"].isin(c) & flow["dst"].isin(c)]["n"].sum()
        touching = inflow["n"].sum() + outflow["n"].sum() - internal
        early = sub[(sub["year"] >= 2019) & (sub["year"] <= 2022)]
        late = sub[(sub["year"] >= 2023) & (sub["year"] <= 2026)]
        rate = ((len(late) / 4) / (len(early) / 4)) if len(early) else np.nan
        st = growth.reindex([s for s in c if s in growth.index]).dropna()
        p = per.reindex(list(c))
        obs = p["n_obs"].sum()
        rows.append(dict(
            tribe=i, venues=len(c),
            top=", ".join(s.split("::", 1)[1][:18] for s in
                          p["arrivals"].nlargest(3).index),
            pop=sub["aid"].nunique(),
            internal=internal / touching if touching else np.nan,
            debut=(p["debut_share"] * p["arrivals"]).sum() / p["arrivals"].sum(),
            exit=(p["exit_share"] * p["n_obs"]).sum() / obs if obs else np.nan,
            trend=rate,
            alive=(st != "dead").mean() if len(st) else np.nan,
        ))
    return pd.DataFrame(rows)


def cmd_detect(args):
    edges, flow, G, comms, mod = detect(args)
    print(f"corridor graph: {G.number_of_nodes()} venues, "
          f"{G.number_of_edges()} edges (>= {args.min_edge} moves); "
          f"{len(comms)} tribes of >= 3 venues, modularity {mod:.3f}")
    ts = tribe_stats(edges, flow, comms, args)
    print(f"\n  {'#':>2} {'ven':>4} {'pop':>7} {'intern':>7} {'debut':>6} "
          f"{'exit':>5} {'trend':>6} {'alive':>6}  top venues")
    for _, r in ts.iterrows():
        tr = f"{r['trend']:.2f}" if pd.notna(r["trend"]) else "  --"
        al = f"{r['alive']:.0%}" if pd.notna(r["alive"]) else "--"
        print(f"  {r['tribe']:>2.0f} {r['venues']:>4.0f} {r['pop']:>7,.0f} "
              f"{r['internal']:>7.0%} {r['debut']:>6.0%} {r['exit']:>5.0%} "
              f"{tr:>6} {al:>6}  {r['top']}")
    print("\ninternal = share of the tribe's moves that stay inside it;")
    print("trend = appearances/year 2023-26 vs 2019-22 (>1 = growing).")


def cmd_cases(args):
    edges, flow, G, comms, mod = detect(args)
    where = {}
    for i, c in enumerate(comms):
        for s in c:
            where[s] = i
    per = ecosystem.venue_stats(edges)

    for label, frag in PROBES.items():
        hits = [s for s in where if frag in s]
        if not hits:
            print(f"\n{label}: probe '{frag}' not in graph")
            continue
        sid = max(hits, key=lambda s: per.loc[s, "arrivals"])
        i = where[sid]
        members = sorted(comms[i],
                         key=lambda s: -per.loc[s, "arrivals"])
        roster = ", ".join(s.split("::", 1)[1][:20] for s in members[:8])
        print(f"\n{label} ({sid.split('::', 1)[1][:30]}) -> tribe {i} "
              f"({len(members)} venues)")
        print(f"  {roster}" + (" ..." if len(members) > 8 else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["detect", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-edge", type=int, default=5)
    args = ap.parse_args(argv)
    return {"detect": cmd_detect, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
