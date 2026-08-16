"""Life-course shapes: do series trajectories cluster, and does shape kill?

Requires: pip install numpy pandas scikit-learn statsmodels

The time-varying hazard (jamdata.dynamics) looks at one transition at a
time. This module looks at the whole curve. Each series with enough
editions becomes one observation: its size trajectory, platform-adjusted
and level-removed, resampled to a fixed grid.

    size_ratio_t = submissions_t / median submissions of ALL itch jams
                   ending the same year          (platform adjustment)
    shape        = log10 size_ratio interpolated to G points on [0,1],
                   minus its own mean            (level removal)

Level is deliberately removed -- the hazard already showed levels kill.
The question here is whether the REMAINING shape (growing, crashing,
u-shaped...) carries any death signal, and whether shapes even cluster.

Censoring caveat: living series are mid-curve; a rise-then-flat living
trajectory may still become rise-then-crash. Shape comparisons between
dead and living lean on the dead curves being complete.

Subcommands:

  shapes -- PCA the shape matrix, GMM by BIC + HDBSCAN on PC scores,
            death rate by cluster, and a logit: dead ~ shape PCs with
            level/cadence/length controls.
  cases  -- exemplar series: their shape cluster, PC scores, and the
            raw size_ratio path, to eyeball whether the cluster label
            matches the visible story.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import features


MIN_EDITIONS = 5
GRID = 8

EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
    "indiequesting::feedback quest",
]


def year_medians(jams_path):
    jams = pd.read_csv(jams_path)
    jams["t"] = jams["ended_at"].map(features.parse_ts)
    jams = jams.dropna(subset=["t"])
    jams["year"] = [t.year for t in jams["t"]]
    subs = pd.to_numeric(jams["submissions"], errors="coerce")
    ok = subs.notna() & (subs > 0)
    return jams[ok].assign(subs=subs[ok]).groupby("year")["subs"].median()


def build_shapes(args):
    eds = pd.read_csv(args.editions)
    growth = pd.read_csv(args.growth)
    ym = year_medians(args.jams)

    eds["t"] = eds["ended_at"].map(features.parse_ts)
    eds = eds.dropna(subset=["t"])
    eds["year"] = [t.year for t in eds["t"]]
    eds = eds[pd.to_numeric(eds["submissions"], errors="coerce") > 0]
    eds["ratio"] = eds["submissions"] / eds["year"].map(ym)
    eds["lr"] = np.log10(eds["ratio"])
    eds = eds.sort_values(["series_id", "edition_index"])

    status = growth.set_index("series_id")["status"]
    rows, meta = [], []
    for sid, g in eds.groupby("series_id"):
        if len(g) < MIN_EDITIONS or sid not in status.index:
            continue
        y = g["lr"].to_numpy()
        x = np.linspace(0, 1, len(y))
        grid = np.interp(np.linspace(0, 1, GRID), x, y)
        level = grid.mean()
        rows.append(grid - level)
        gaps = g["t"].diff().dt.days.dropna()
        meta.append(dict(
            sid=sid, level=level, n_eds=len(y),
            loggap=np.log10(max(float(gaps.median()), 1.0)) if len(gaps) else np.nan,
            dead=1 if status[sid] == "dead" else 0,
        ))
    S = np.vstack(rows)
    return S, pd.DataFrame(meta)


def pca_scores(S, k=3):
    from sklearn.decomposition import PCA
    p = PCA(n_components=k, random_state=0)
    Z = p.fit_transform(S)
    return p, Z


def cmd_shapes(args):
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import HDBSCAN
    from sklearn.metrics import silhouette_score
    import statsmodels.formula.api as smf

    S, meta = build_shapes(args)
    print(f"series with >= {MIN_EDITIONS} editions: {len(meta)} "
          f"(dead {meta.dead.mean():.0%})")

    p, Z = pca_scores(S)
    print("\nshape PCs (share of variance, loading pattern over the grid):")
    for i, (evr, comp) in enumerate(zip(p.explained_variance_ratio_, p.components_)):
        pat = " ".join(f"{c:+.2f}" for c in comp)
        print(f"  PC{i + 1} {evr:.0%}  [{pat}]")

    bics = {}
    for k in range(2, 8):
        gm = GaussianMixture(n_components=k, n_init=20, random_state=0,
                             covariance_type="full").fit(Z)
        bics[k] = gm.bic(Z)
    k_best = min(bics, key=bics.get)
    gm = GaussianMixture(n_components=k_best, n_init=20, random_state=0,
                         covariance_type="full").fit(Z)
    lab = gm.predict(Z)
    sil = silhouette_score(Z, lab) if len(set(lab)) > 1 else float("nan")
    hdb = HDBSCAN(min_cluster_size=8).fit(Z)
    noise = float(np.mean(hdb.labels_ == -1))
    ncl = len(set(hdb.labels_)) - (1 if -1 in hdb.labels_ else 0)
    print(f"\nGMM BIC prefers k={k_best} (silhouette {sil:.3f}); "
          f"HDBSCAN: {ncl} dense clusters, {noise:.0%} noise")

    meta["cluster"] = lab
    print("\ncluster profiles (mean shape over the grid, death rate):")
    for c in sorted(set(lab)):
        idx = meta.index[meta.cluster == c]
        mshape = S[idx].mean(axis=0)
        pat = " ".join(f"{v:+.2f}" for v in mshape)
        sub = meta.loc[idx]
        print(f"  c{c}: n={len(sub):<3} stopped {sub.dead.mean():.0%}  "
              f"lvl {sub.level.median():+.2f}  eds {sub.n_eds.median():.0f}  "
              f"[{pat}]")

    d = meta.copy()
    for i in range(Z.shape[1]):
        d[f"pc{i + 1}"] = Z[:, i]
    d = d.dropna(subset=["loggap"])
    m = smf.logit("dead ~ pc1 + pc2 + pc3 + level + np.log10(n_eds) + loggap",
                  data=d).fit(disp=0)
    print("\nlogit dead ~ shape PCs + level/length/cadence controls:")
    orr, ci, pv = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    for name in m.params.index:
        star = " *" if pv[name] < 0.05 else ""
        print(f"  {name:<18} OR {orr[name]:6.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={pv[name]:.4f}{star}")
    print("\nCaution: n_eds and loggap here are NOT survival effects. Death is")
    print("judged by silence > k x the series' own median gap, so slow-cadence")
    print("series get their deaths detected later; in a cross-section that")
    print("manufactures a protective loggap. The transition-level hazard")
    print("(jamdata.dynamics) is the causal-reading surface; this logit only")
    print("asks whether shape PCs add signal, holding those artifacts fixed.")


def cmd_cases(args):
    from sklearn.mixture import GaussianMixture

    S, meta = build_shapes(args)
    p, Z = pca_scores(S)
    from sklearn.cluster import HDBSCAN  # noqa: F401  (parity of env check)
    bics = {}
    for k in range(2, 8):
        gm = GaussianMixture(n_components=k, n_init=20, random_state=0,
                             covariance_type="full").fit(Z)
        bics[k] = gm.bic(Z)
    k_best = min(bics, key=bics.get)
    gm = GaussianMixture(n_components=k_best, n_init=20, random_state=0,
                         covariance_type="full").fit(Z)
    meta["cluster"] = gm.predict(Z)

    print("exemplars: cluster, PC scores, level-removed shape:")
    for frag in EXEMPLARS:
        hit = meta.index[meta["sid"].str.contains(frag, regex=False)]
        if len(hit) == 0:
            print(f"\n  ({frag}: < {MIN_EDITIONS} editions, not in frame)")
            continue
        i = hit[0]
        r = meta.loc[i]
        pat = " ".join(f"{v:+.2f}" for v in S[i])
        dead = "DEAD" if r.dead else "alive"
        pcs = " ".join(f"pc{j + 1} {Z[i, j]:+.2f}" for j in range(Z.shape[1]))
        print(f"\n  {r.sid[:52]}  [c{r.cluster}, {dead}, {r.n_eds} eds]")
        print(f"    {pcs}   level {r.level:+.2f}")
        print(f"    shape [{pat}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["shapes", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--jams", default="data/jams.csv")
    args = ap.parse_args(argv)
    return {"shapes": cmd_shapes, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
