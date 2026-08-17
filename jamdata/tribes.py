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
  flows  -- tribe x tribe movement: volumes, independence lifts, net
            balances, arrival composition per tribe, and the career
            stage (appearance index) of movers on each corridor --
            does the craft tribe absorb the pool's experienced people?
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


def cmd_flows(args):
    edges, flow, G, comms, mod = detect(args)
    where = {s: i for i, c in enumerate(comms) for s in c}
    names = {i: " / ".join(
        s.split("::", 1)[1][:14] for s in
        ecosystem.venue_stats(edges).reindex(list(c))["arrivals"]
        .nlargest(2).index) for i, c in enumerate(comms)}

    f2 = flow.copy()
    f2["ts"] = f2["src"].map(where)
    f2["td"] = f2["dst"].map(where)
    f2 = f2.dropna(subset=["ts", "td"]).astype({"ts": int, "td": int})
    top = sorted(set(f2["ts"]) | set(f2["td"]))[:6]
    M = (f2.groupby(["ts", "td"])["n"].sum()
         .unstack(fill_value=0).reindex(index=top, columns=top, fill_value=0))
    out, inn = M.sum(axis=1), M.sum(axis=0)
    exp = np.outer(out, inn) / M.values.sum()
    print("tribe x tribe moves (rows = from; lift vs independence in "
          "brackets; diagonal = internal):")
    for i in top:
        cells = " ".join(
            f"{M.loc[i, j]:>6.0f}[{M.loc[i, j] / exp[top.index(i), top.index(j)]:4.1f}]"
            for j in top)
        print(f"  t{i} {cells}  {names[i][:30]}")

    print("\nnet exchange between tribe pairs (positive = row tribe gains):")
    for i in top:
        for j in top:
            if j <= i:
                continue
            net = M.loc[j, i] - M.loc[i, j]
            vol = M.loc[j, i] + M.loc[i, j]
            if vol >= 100:
                gain = i if net > 0 else j
                print(f"  t{gain} +{abs(net):>4.0f} (of {vol:>5.0f} exchanged) "
                      f"from t{j if gain == i else i}   "
                      f"[{names[gain][:26]} <- {names[j if gain == i else i][:26]}]")

    # career stage of movers per corridor
    e = edges.sort_values(["aid", "t"]).copy()
    e["k"] = e.groupby("aid").cumcount()
    mv = e[e["prev"].notna() & (e["prev"] != e["sid"])].copy()
    mv["ts"] = mv["prev"].map(where)
    mv["td"] = mv["sid"].map(where)
    mv = mv.dropna(subset=["ts", "td"]).astype({"ts": int, "td": int})
    print("\ncareer stage at the move (median appearance index k):")
    print(f"  all moves: {mv['k'].median():.0f}")
    for a, b in [(0, 2), (2, 0), (0, 1), (1, 0), (1, 2), (2, 1)]:
        sub = mv[(mv["ts"] == a) & (mv["td"] == b)]
        if len(sub) >= 50:
            print(f"  t{a} -> t{b}: k={sub['k'].median():.0f}  (n={len(sub)})")

    # arrival composition of each big tribe
    e["debut"] = e["prev"].isna()
    print("\narrival composition (debut / same tribe / other tribes):")
    for i in top:
        c = comms[i]
        sub = e[e["sid"].isin(c)]
        deb = sub["debut"].mean()
        prev_t = sub["prev"].map(where)
        same = (prev_t == i).mean()
        print(f"  t{i}: debut {deb:.0%}, intra {same:.0%}, "
              f"cross {1 - deb - same:.0%}   {names[i][:30]}")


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
    ap.add_argument("cmd", choices=["detect", "flows", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-edge", type=int, default=5)
    args = ap.parse_args(argv)
    return {"detect": cmd_detect, "flows": cmd_flows,
            "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
