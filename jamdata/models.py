"""Model-based analyses that need third-party packages.

Unlike the rest of jamdata (stdlib only), this module requires:

    pip install numpy scipy scikit-learn pandas statsmodels

Two subcommands:

  clusters -- the unsupervised check on the venue typology, done
              properly: Gaussian mixtures selected by BIC, Ward
              hierarchical clustering (dendrogram coordinates exported
              for the report), HDBSCAN as a density-based test of
              "continuum vs real clusters", and ARI against the
              hand-made six types.
  hazard   -- the discrete-time survival model the README always
              promised: one row per (series, edition) transition,
              logit of "the series ends here" on early-half retention,
              cohort_ratio, size, cadence, and venue type, with
              standard errors clustered by series.
  people   -- the same unsupervised check applied to AUTHORS: repeat
              authors featurized (appearances, mobility, giving,
              receiving, span, home-venue size), GMM by BIC, HDBSCAN
              noise share, and per-cluster "still active" rates.
  dyads    -- and to AUTHOR x SERIES relationships: visits, loyalty
              (share of the author's activity spent here), author
              scale, giving here; plus the series-level question of
              whether home-base relationships predict survival beyond
              retention.

Feature construction is shared with jamdata.deep via _typology_rows.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import deep


def build_features(args):
    rows = deep._typology_rows(args)
    df = pd.DataFrame(rows)
    feats = ["vet", "ext", "logNout", "logSize", "logGap"]
    X = (df[feats] - df[feats].mean()) / df[feats].std(ddof=0)
    return df, X.to_numpy(), feats


def cmd_clusters(args):
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

    df, X, feats = build_features(args)
    print(f"n={len(df)}, features: {feats} (z-scored)\n")

    print("k-means silhouette / GMM BIC by k:")
    bics = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        sil = silhouette_score(X, km.labels_)
        gm = GaussianMixture(n_components=k, n_init=20, random_state=0,
                             covariance_type="full").fit(X)
        bics[k] = gm.bic(X)
        print(f"  k={k}: silhouette {sil:.3f}   BIC {bics[k]:.0f}")
    k_best = min(bics, key=bics.get)
    print(f"BIC prefers k={k_best}")

    hdb = HDBSCAN(min_cluster_size=8).fit(X)
    noise = float(np.mean(hdb.labels_ == -1))
    n_cl = len(set(hdb.labels_)) - (1 if -1 in hdb.labels_ else 0)
    print(f"\nHDBSCAN (min_cluster_size=8): {n_cl} density clusters, "
          f"{noise:.0%} of series labeled noise")
    print("A mostly-noise answer means the space has no dense islands -- the")
    print("venue types are interpretive regions of a continuum, not discoveries.")

    gm = GaussianMixture(n_components=k_best, n_init=20, random_state=0,
                         covariance_type="full").fit(X)
    lab = gm.predict(X)
    print(f"\nGMM k={k_best} vs hand typology: "
          f"ARI {adjusted_rand_score(df['type'], lab):.3f}")
    df["cluster"] = lab
    prof = df.groupby("cluster").agg(
        n=("sid", "size"), stopped=("dead", "mean"), vet=("vet", "median"),
        ext=("ext", "median"), Nout=("Nout", "median"), ret=("ret", "median"),
        gap=("logGap", lambda s: 10 ** s.median()),
    ).sort_values("stopped")
    for c, r in prof.iterrows():
        top = df[df.cluster == c]["type"].value_counts().head(3)
        top = ", ".join(f"{t}:{v}" for t, v in top.items())
        print(f"  n={r['n']:<3.0f} stopped {r['stopped']:.0%}  vet {r['vet']:.0%} "
              f"ext {r['ext']:.2f} N_out {r['Nout']:.0f} gap {r['gap']:.0f}d "
              f"ret {r['ret']:.1%}  [{top}]")

    Z = linkage(X, method="ward")
    for k in (4, 6):
        wl = fcluster(Z, k, criterion="maxclust")
        print(f"Ward k={k}: ARI vs types {adjusted_rand_score(df['type'], wl):.3f}, "
              f"ARI vs GMM {adjusted_rand_score(lab, wl):.3f}")

    if args.dendro_out:
        dd = dendrogram(Z, no_plot=True, truncate_mode="lastp", p=24)
        import json
        leaves = []
        for leaf_x, cnt in zip(dd["ivl"], [1] * len(dd["ivl"])):
            leaves.append(str(leaf_x))
        # per merged leaf: size, stopped share, dominant type
        order = dendrogram(Z, no_plot=True)["leaves"]
        wl = fcluster(Z, 24, criterion="maxclust")
        out = {"icoord": dd["icoord"], "dcoord": dd["dcoord"], "ivl": dd["ivl"]}
        with open(args.dendro_out, "w") as fh:
            json.dump(out, fh)
        print(f"dendrogram coordinates -> {args.dendro_out}")


def cmd_hazard(args):
    import statsmodels.formula.api as smf

    import csv
    from collections import defaultdict

    df, _, _ = build_features(args)
    tp = df.set_index("sid")

    # early-half retention per series (guards against reverse causation)
    early = {}
    with open(args.flows, encoding="utf-8") as fh:
        by_s = defaultdict(list)
        for r in csv.DictReader(fh):
            v = deep._f(r["retention_rate"])
            if v is not None:
                by_s[r["series_id"]].append((int(r["edition_index"]), v))
    for sid, vals in by_s.items():
        vals.sort()
        if len(vals) >= 2:
            half = vals[: max(1, len(vals) // 2)]
            early[sid] = float(np.median([v for _, v in half]))

    # one row per edition transition; event = this was the final edition
    # of a series judged dead. The censored last edition of a living
    # series contributes no risk row.
    with open(args.editions, encoding="utf-8") as fh:
        eds = list(csv.DictReader(fh))
    by_series = defaultdict(list)
    for e in eds:
        by_series[e["series_id"]].append(e)
    rows = []
    for sid, es in by_series.items():
        if sid not in tp.index or sid not in early:
            continue
        es.sort(key=lambda e: int(e["edition_index"]))
        dead = tp.loc[sid, "dead"] == 1
        n = len(es)
        for i, e in enumerate(es):
            if i == n - 1 and not dead:
                continue  # censored
            subs = deep._f(e["submissions"]) or 1
            rows.append(dict(
                sid=sid, event=int(i == n - 1 and dead),
                edition_index=i, log_size=np.log10(max(subs, 1)),
                early_ret=early[sid],
                cohort=tp.loc[sid].get("ret", np.nan),  # placeholder replaced below
            ))
    haz = pd.DataFrame(rows)
    # series-level covariates
    for col in ("vet", "ext", "logNout", "logGap", "type"):
        haz[col] = haz["sid"].map(tp[col])
    with open(args.growth, encoding="utf-8") as fh:
        cr = {r["series_id"]: deep._f(r.get("cohort_ratio"))
              for r in csv.DictReader(fh)}
    haz["cohort"] = haz["sid"].map(cr)
    haz = haz.dropna(subset=["cohort"])
    haz["early_ret10"] = haz["early_ret"] * 10  # per +10pt retention

    print(f"edition-transition rows: {len(haz)}, series: {haz.sid.nunique()}, "
          f"events (final editions of dead series): {haz.event.sum()}")

    m = smf.logit(
        "event ~ early_ret10 + cohort + log_size + edition_index + logGap + C(type)",
        data=haz).fit(disp=0, cov_type="cluster", cov_kwds={"groups": haz["sid"]})
    print("\ndiscrete-time hazard (logit, SE clustered by series), odds ratios:")
    orr = np.exp(m.params)
    ci = np.exp(m.conf_int())
    for name in m.params.index:
        star = " *" if m.pvalues[name] < 0.05 else ""
        print(f"  {name:<22} OR {orr[name]:.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={m.pvalues[name]:.4f}{star}")
    print("\nearly_ret10 is the odds ratio per +10pt of early-half retention.")
    print("If it stays below 1 with everything controlled, the paper's central")
    print("claim survives its first true multivariate model.")


def _author_frame(args):
    """Per-entry frame with within-jam giving/receiving percentiles."""
    import csv
    import datetime as dt
    from collections import defaultdict

    slug_to_id = {}
    with open(args.jam_pages, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["jam_id"]:
                slug_to_id[r["slug"]] = r["jam_id"]
    jam_series, jam_time = {}, {}
    with open(args.editions, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jid = slug_to_id.get(r["slug"])
            t = deep.parse_ts(r["ended_at"])
            if jid and t:
                jam_series[jid] = r["series_id"]
                jam_time[jid] = t
    recs = []
    with open(args.entries, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            jid = r["jam_id"]
            if jid not in jam_series or not r["author_id"]:
                continue
            recs.append((r["author_id"], jid, jam_series[jid], jam_time[jid],
                         deep._f(r["coolness"]), deep._f(r["rating_count"])))
    df = pd.DataFrame(recs, columns=["aid", "jid", "sid", "t", "give", "recv"])
    for col in ("give", "recv"):
        df[col + "_p"] = df.groupby("jid")[col].rank(pct=True)
        big = df.groupby("jid")["aid"].transform("size") >= 8
        df.loc[~big, col + "_p"] = np.nan
    df["size"] = df.groupby("jid")["aid"].transform("size")
    return df


def _unsup(X, label, kmax=8, hdb_min=100, hdb_sample=60000, seed=0):
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import HDBSCAN

    bics = {}
    for k in range(2, kmax + 1):
        gm = GaussianMixture(n_components=k, n_init=5, random_state=seed,
                             covariance_type="full").fit(X)
        bics[k] = gm.bic(X)
    k_best = min(bics, key=bics.get)
    gm = GaussianMixture(n_components=k_best, n_init=10, random_state=seed,
                         covariance_type="full").fit(X)
    lab = gm.predict(X)
    idx = np.arange(len(X))
    if len(X) > hdb_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), hdb_sample, replace=False)
    hdb = HDBSCAN(min_cluster_size=hdb_min, copy=True).fit(X[idx])
    noise = float(np.mean(hdb.labels_ == -1))
    ncl = len(set(hdb.labels_)) - (1 if -1 in hdb.labels_ else 0)
    print(f"{label}: GMM BIC prefers k={k_best}; HDBSCAN finds {ncl} dense "
          f"clusters with {noise:.0%} noise"
          + (f" (on a {hdb_sample:,} sample)" if len(X) > hdb_sample else ""))
    return lab, k_best


def cmd_people(args):
    df = _author_frame(args)
    now = df["t"].max()
    g = df.sort_values("t").groupby("aid")
    A = pd.DataFrame({
        "n": g.size(),
        "nseries": g["sid"].nunique(),
        "give": g["give_p"].mean(),
        "recv": g["recv_p"].mean(),
        "span": (g["t"].max() - g["t"].min()).dt.days,
        "size": g["size"].median(),
        "last": g["t"].max(),
    })
    A = A[(A["n"] >= 2)].dropna(subset=["give", "recv"])
    A["mobility"] = (A["nseries"] - 1) / (A["n"] - 1)
    A["active"] = (now - A["last"]).dt.days <= 365
    feats = pd.DataFrame({
        "logN": np.log10(A["n"]),
        "mobility": A["mobility"],
        "give": A["give"],
        "recv": A["recv"],
        "logSpan": np.log10(1 + A["span"]),
        "logSize": np.log10(A["size"]),
    })
    X = ((feats - feats.mean()) / feats.std(ddof=0)).to_numpy()
    print(f"repeat authors featurized: {len(A):,}")
    lab, k = _unsup(X, "authors")
    A["cluster"] = lab
    prof = A.groupby("cluster").agg(
        n_authors=("n", "size"), appearances=("n", "median"),
        mobility=("mobility", "median"), give=("give", "median"),
        recv=("recv", "median"), span=("span", "median"),
        jam_size=("size", "median"), active=("active", "mean"),
    ).sort_values("active", ascending=False)
    print("\nauthor clusters (sorted by still-active-in-final-year share):")
    for c, r in prof.iterrows():
        print(f"  n={r['n_authors']:>6,.0f}  apps {r['appearances']:.0f}  "
              f"mobility {r['mobility']:.2f}  give {r['give']:.2f}  recv {r['recv']:.2f}  "
              f"span {r['span']:.0f}d  jam {r['jam_size']:.0f}  active {r['active']:.0%}")


def cmd_dyads(args):
    df = _author_frame(args)
    tot = df.groupby("aid").size()
    d = df.groupby(["aid", "sid"]).agg(
        visits=("jid", "nunique"), give=("give_p", "mean"),
        first=("t", "min"), last=("t", "max"))
    d["tenure"] = (d["last"] - d["first"]).dt.days
    d = d.join(tot.rename("total"), on="aid")
    d["loyalty"] = d["visits"] / d["total"]
    d = d[d["total"] >= 2].dropna(subset=["give"])
    feats = pd.DataFrame({
        "logV": np.log10(d["visits"]),
        "loyalty": d["loyalty"],
        "logTotal": np.log10(d["total"]),
        "give": d["give"],
        "logTenure": np.log10(1 + d["tenure"]),
    })
    X = ((feats - feats.mean()) / feats.std(ddof=0)).to_numpy()
    print(f"author x series dyads (author has >=2 entries): {len(d):,}")
    lab, k = _unsup(X, "dyads")
    d["cluster"] = lab
    prof = d.groupby("cluster").agg(
        n=("visits", "size"), visits=("visits", "median"),
        loyalty=("loyalty", "median"), total=("total", "median"),
        give=("give", "median"), tenure=("tenure", "median"),
    ).sort_values("loyalty", ascending=False)
    print("\ndyad clusters (sorted by loyalty):")
    for c, r in prof.iterrows():
        print(f"  n={r['n']:>7,.0f}  visits {r['visits']:.0f}  loyalty {r['loyalty']:.2f}  "
              f"author-total {r['total']:.0f}  give {r['give']:.2f}  tenure {r['tenure']:.0f}d")

    # home-base share per series vs survival, controlling retention
    d["home"] = (d["visits"] >= 2) & (d["loyalty"] >= 0.5)
    per = d.groupby("sid").agg(homes=("home", "sum"), dy=("home", "size"))
    per = per[per["dy"] >= 20]
    per["home_share"] = per["homes"] / per["dy"]
    import csv
    with open(args.growth, encoding="utf-8") as fh:
        growth = {r["series_id"]: r for r in csv.DictReader(fh)}
    per["dead"] = [1 if growth.get(s, {}).get("status") == "dead" else 0 for s in per.index]
    per["ret"] = [deep._f(growth.get(s, {}).get("retention")) for s in per.index]
    per = per.dropna(subset=["ret"])
    from scipy.stats import spearmanr
    r_hd, p_hd = spearmanr(per["home_share"], per["dead"])
    r_rd, _ = spearmanr(per["ret"], per["dead"])
    r_hr, _ = spearmanr(per["home_share"], per["ret"])
    pr = (r_hd - r_rd * r_hr) / np.sqrt((1 - r_rd**2) * (1 - r_hr**2))
    print(f"\nseries-level ({len(per)} series with >=20 dyads):")
    print(f"  home-base share ~ stopped: rho {r_hd:+.3f} (p={p_hd:.4f})")
    print(f"  partial, retention controlled: {pr:+.3f}")
    print("  Home-base relationships are the dyad face of retention; the partial")
    print("  says whether they carry information beyond the headline rate.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["clusters", "hazard", "people", "dyads"])
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--dendro-out", default="")
    args = ap.parse_args(argv)
    return {"clusters": cmd_clusters, "hazard": cmd_hazard,
            "people": cmd_people, "dyads": cmd_dyads}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
