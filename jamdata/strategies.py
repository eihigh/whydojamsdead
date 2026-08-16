"""Survival strategies: what sustainable venues actually do with people.

Requires: pip install numpy pandas scipy scikit-learn statsmodels

The flow modules produced a vocabulary -- gateway, club, school,
island, pass-through. This module asks whether those are real regions
of a strategy space. Each venue becomes one row of flow behavior:

    debut_share   share of arrivals that are ecosystem debuts (gateway)
    stay_share    share of next steps that stay here (club)
    exit_share    share of next steps that leave the frame (terminal)
    conv          first-visit conversion, opportunity-conditioned
    ret           median next-edition retention (flows)
    net_bal       (moves in - moves out) / (in + out)  (importer +1)
    logsize       log10 median submissions
    loggap        log10 median gap days

House-style structure check (GMM by BIC, HDBSCAN noise share), then
per-strategy sustainability: share still alive, median editions held,
platform-adjusted growth. Mortality is an annotation here, not the
subject: the question is what the living do differently, and which
strategies hold their people vs rent them.

Subcommands:

  space -- build, cluster, profile.
  cases -- named venues with their full flow row and strategy label.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import ecosystem, adoption


EXEMPLARS = [
    "gmtk game jam", "aquaxv::brackeys game jam", "godot wild",
    "zahranworrell::mini jam", "trijam::trijam", "scorespace jam",
    "themed horror", "ebitengine", "autumn lisp", "caveware::scream jam",
    "7drl", "ost composing",
]

FEATS = ["debut_share", "stay_share", "exit_share", "conv", "ret",
         "net_bal", "logsize", "loggap"]


def build_space(args):
    edges = ecosystem.build_edges(args)
    per = ecosystem.venue_stats(edges)
    flow, out_tot, in_tot = ecosystem.flow_tables(edges)
    net = (in_tot.sub(out_tot, fill_value=0)
           / in_tot.add(out_tot, fill_value=0))
    first = adoption.build_first_visits(args)
    conv = first.groupby("sid")["ret"].mean()

    growth = pd.read_csv(args.growth).set_index("series_id")
    flows = pd.read_csv(args.flows)
    ret = (flows.dropna(subset=["retention_rate"])
           .groupby("series_id")["retention_rate"].median())

    df = per[per["arrivals"] >= args.min_arrivals].copy()
    df["conv"] = conv
    df["ret"] = ret
    df["net_bal"] = net
    df = df.join(growth[["status", "n_editions", "growth",
                         "median_submissions", "median_gap_days"]],
                 how="inner")
    df["logsize"] = np.log10(pd.to_numeric(df["median_submissions"],
                                           errors="coerce"))
    df["loggap"] = np.log10(pd.to_numeric(df["median_gap_days"],
                                          errors="coerce"))
    df["alive"] = (df["status"] != "dead").astype(int)
    df = df.dropna(subset=FEATS)
    return df


def cluster(df, seed=0):
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import HDBSCAN

    X = ((df[FEATS] - df[FEATS].mean()) / df[FEATS].std(ddof=0)).to_numpy()
    bics = {}
    for k in range(2, 8):
        gm = GaussianMixture(n_components=k, n_init=20, random_state=seed,
                             covariance_type="full").fit(X)
        bics[k] = gm.bic(X)
    k_best = min(bics, key=bics.get)
    gm = GaussianMixture(n_components=k_best, n_init=20, random_state=seed,
                         covariance_type="full").fit(X)
    lab = gm.predict(X)
    hdb = HDBSCAN(min_cluster_size=5, copy=True).fit(X)
    noise = float(np.mean(hdb.labels_ == -1))
    ncl = len(set(hdb.labels_)) - (1 if -1 in hdb.labels_ else 0)
    return lab, k_best, ncl, noise


def cmd_space(args):
    df = build_space(args)
    print(f"venues in the strategy space (>= {args.min_arrivals} arrivals, "
          f"full flow row): {len(df)}, alive {df.alive.mean():.0%}")

    lab, k_best, ncl, noise = cluster(df)
    print(f"GMM BIC prefers k={k_best}; HDBSCAN: {ncl} dense clusters, "
          f"{noise:.0%} noise")
    df["cluster"] = lab

    print("\nstrategy profiles (medians; sustainability on the right):")
    print(f"  {'':>3} {'n':>3} {'debut':>6} {'stay':>5} {'exit':>5} "
          f"{'conv':>5} {'ret':>5} {'net':>5} {'size':>5} {'gap':>4}  "
          f"{'alive':>6} {'eds':>4} {'growth':>7}")
    prof = df.groupby("cluster")
    for c, g in prof:
        gr = pd.to_numeric(g["growth"], errors="coerce").median()
        print(f"  c{c:<2} {len(g):>3} {g.debut_share.median():>6.0%} "
              f"{g.stay_share.median():>5.0%} {g.exit_share.median():>5.0%} "
              f"{g.conv.median():>5.0%} {g.ret.median():>5.1%} "
              f"{g.net_bal.median():>+5.2f} "
              f"{10 ** g.logsize.median():>5.0f} "
              f"{10 ** g.loggap.median():>4.0f}d "
              f"{g.alive.mean():>6.0%} {g.n_editions.median():>4.0f} "
              f"{gr:>+7.2f}")

    print("\nmembers of the smallest clusters (the distinctive strategies):")
    for c, g in sorted(prof, key=lambda cg: len(cg[1]))[:3]:
        names = ", ".join(s.split("::", 1)[1][:22] for s in g.index[:6])
        print(f"  c{c}: {names}")


def cmd_cases(args):
    df = build_space(args)
    lab, *_ = cluster(df)
    df["cluster"] = lab
    print(f"{'venue':<36} {'c':>2} {'debut':>6} {'stay':>5} {'exit':>5} "
          f"{'conv':>5} {'ret':>5} {'net':>5}  status")
    for frag in EXEMPLARS:
        hits = [s for s in df.index if frag in s]
        if not hits:
            continue
        sid = max(hits, key=lambda s: df.loc[s, "arrivals"])
        r = df.loc[sid]
        print(f"{sid.split('::', 1)[1][:35]:<36} c{r['cluster']:<1.0f} "
              f"{r['debut_share']:>6.0%} {r['stay_share']:>5.0%} "
              f"{r['exit_share']:>5.0%} {r['conv']:>5.0%} {r['ret']:>5.1%} "
              f"{r['net_bal']:>+5.2f}  {r['status']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["space", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-first", type=int, default=50)
    ap.add_argument("--min-arrivals", type=int, default=150)
    args = ap.parse_args(argv)
    return {"space": cmd_space, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
