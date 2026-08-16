"""Shared-audience geometry: who overlaps with whom, and does it matter?

Requires: pip install numpy pandas scikit-learn statsmodels scipy

Venues share participants. That overlap defines a geometry: series that
draw from the same pool sit close, isolated venues sit alone. This
module builds it without hand-drawn thresholds:

    M[s, a] = (1 + log2 visits of author a to series s) * idf(a)
    idf(a)  = log(n_series / n_series a appears in)   -- tourists who
              appear everywhere carry little locational information
    embed   = row-normalized TruncatedSVD(k=32) of M  -- cosine ready

Subcommands:

  embed   -- structure check (GMM/HDBSCAN over the embedding, death
             rate by community) and an isolation logit: does the mean
             cosine to the 5 nearest venues predict death beyond
             retention/size/cadence/length?
  migrate -- behavioral validation: after a series dies, do its authors
             disproportionately surface at its nearest neighbors?
             Compares neighbor share of post-death entries against
             those neighbors' share of everyone's entries in the same
             window (lift > 1 = the geometry is real).
  cases   -- nearest neighbors of exemplar venues, with cosine, status
             and shared-author counts, to eyeball plausibility.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import features


K = 32
EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
]


def load_entries(args):
    """(author, series, jam, time) long frame restricted to scored series."""
    jp = pd.read_csv(args.jam_pages, dtype=str)
    slug_to_id = jp.dropna(subset=["jam_id"]).set_index("slug")["jam_id"]
    eds = pd.read_csv(args.editions)
    eds["jam_id"] = eds["slug"].map(slug_to_id)
    eds["t"] = eds["ended_at"].map(features.parse_ts)
    eds = eds.dropna(subset=["jam_id", "t"])
    ent = pd.read_csv(args.entries, dtype=str, usecols=["jam_id", "author_id"])
    ent = ent.dropna(subset=["author_id"])
    ent = ent.merge(eds[["jam_id", "series_id", "t"]], on="jam_id", how="inner")
    growth = pd.read_csv(args.growth)
    status = growth.set_index("series_id")["status"]
    ent = ent[ent["series_id"].isin(status.index)]
    return ent, status, growth


def build_embedding(ent):
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD

    visits = (ent.groupby(["series_id", "author_id"])["jam_id"]
              .nunique().rename("v").reset_index())
    sids = visits["series_id"].astype("category")
    aids = visits["author_id"].astype("category")
    n_s = len(sids.cat.categories)
    a_nseries = visits.groupby("author_id")["series_id"].nunique()
    idf = np.log(n_s / a_nseries)
    w = (1 + np.log2(visits["v"])) * idf.reindex(visits["author_id"]).to_numpy()
    M = csr_matrix((w, (sids.cat.codes, aids.cat.codes)),
                   shape=(n_s, len(aids.cat.categories)))
    svd = TruncatedSVD(n_components=K, random_state=0)
    Z = svd.fit_transform(M)
    Z = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    return list(sids.cat.categories), Z, svd, visits, M


def neighbor_table(M, topn=5):
    """Exact cosine on the sparse tf-idf rows.

    The SVD embedding is kept for clustering only: its low-rank
    reconstruction manufactures cosine ~0.8 "neighbors" that share zero
    actual authors (small venues get projected onto whatever latent
    direction is nearest). Exact cosine cannot -- similarity requires
    genuinely shared authors.
    """
    from sklearn.preprocessing import normalize
    Mn = normalize(M)
    C = (Mn @ Mn.T).toarray()
    np.fill_diagonal(C, -np.inf)
    order = np.argsort(-C, axis=1)[:, :topn]
    return C, order


def cmd_embed(args):
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import HDBSCAN
    import statsmodels.formula.api as smf

    ent, status, growth = load_entries(args)
    sid_list, Z, svd, _, M = build_embedding(ent)
    print(f"series embedded: {len(sid_list)} (SVD k={K}, "
          f"var explained {svd.explained_variance_ratio_.sum():.0%})")

    bics = {}
    for k in range(2, 9):
        gm = GaussianMixture(n_components=k, n_init=10, random_state=0,
                             covariance_type="full").fit(Z[:, :8])
        bics[k] = gm.bic(Z[:, :8])
    k_best = min(bics, key=bics.get)
    gm = GaussianMixture(n_components=k_best, n_init=10, random_state=0,
                         covariance_type="full").fit(Z[:, :8])
    lab = gm.predict(Z[:, :8])
    hdb = HDBSCAN(min_cluster_size=5, copy=True).fit(Z[:, :8])
    noise = float(np.mean(hdb.labels_ == -1))
    ncl = len(set(hdb.labels_)) - (1 if -1 in hdb.labels_ else 0)
    print(f"GMM (first 8 dims) BIC prefers k={k_best}; "
          f"HDBSCAN: {ncl} dense clusters, {noise:.0%} noise")

    st = status.reindex(sid_list)
    dead = (st == "dead").astype(int).to_numpy()
    for c in sorted(set(lab)):
        m = lab == c
        print(f"  c{c}: n={m.sum():<3} stopped {dead[m].mean():.0%}")

    C, order = neighbor_table(M)
    iso = np.sort(C, axis=1)[:, -5:].mean(axis=1)  # mean cosine to top-5

    iso = (iso - iso.mean()) / iso.std()  # z-score: OR per 1 sd of connectedness
    g = growth.set_index("series_id").reindex(sid_list)
    d = pd.DataFrame(dict(
        sid=sid_list, dead=dead, close5=iso,
        ret=pd.to_numeric(g["retention"], errors="coerce") * 10,
        logsize=np.log10(pd.to_numeric(g["median_submissions"], errors="coerce")),
        loggap=np.log10(pd.to_numeric(g["median_gap_days"], errors="coerce")),
        logeds=np.log10(pd.to_numeric(g["n_editions"], errors="coerce")),
    )).dropna()
    m = smf.logit("dead ~ close5 + ret + logsize + loggap + logeds",
                  data=d).fit(disp=0)
    print(f"\nisolation logit over {len(d)} series (close5 = mean cosine to "
          f"5 nearest venues; higher = better-connected):")
    orr, ci, pv = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    for name in m.params.index:
        star = " *" if pv[name] < 0.05 else ""
        print(f"  {name:<10} OR {orr[name]:6.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={pv[name]:.4f}{star}")
    print("(cross-sectional: loggap/logeds absorb the death-detection artifact,")
    print(" see jamdata.trajectory's caution)")


def cmd_migrate(args):
    ent, status, growth = load_entries(args)
    sid_list, Z, _, _, M = build_embedding(ent)
    C, order = neighbor_table(M)
    idx = {s: i for i, s in enumerate(sid_list)}

    last_t = ent.groupby("series_id")["t"].max()
    lifts, details = [], []
    for sid in [s for s in sid_list if status.get(s) == "dead"]:
        Td = last_t[sid]
        authors = set(ent.loc[ent["series_id"] == sid, "author_id"])
        post_all = ent[(ent["t"] > Td) & (ent["series_id"] != sid)]
        post_own = post_all[post_all["author_id"].isin(authors)]
        if len(post_own) < 20:
            continue
        nb = [sid_list[j] for j in order[idx[sid]]]
        own_share = post_own["series_id"].isin(nb).mean()
        base_share = post_all["series_id"].isin(nb).mean()
        if base_share == 0:
            continue
        lifts.append(own_share / base_share)
        details.append((sid, len(post_own), own_share, base_share))
    lifts = np.array(lifts)
    print(f"dead series with >=20 post-death entries by their authors: {len(lifts)}")
    print(f"neighbor lift (authors' share at the 5 nearest venues / everyone's")
    print(f"share there, same window): median {np.median(lifts):.2f}, "
          f"IQR {np.percentile(lifts, 25):.2f}-{np.percentile(lifts, 75):.2f}, "
          f"share of series with lift>1: {(lifts > 1).mean():.0%}")
    details.sort(key=lambda d: -d[1])
    print("\nlargest diasporas:")
    for sid, n, own, base in details[:8]:
        print(f"  {sid[:44]:<45} n={n:<5} to-neighbors {own:.1%} "
              f"(baseline {base:.1%}, lift {own / base:.1f})")


def cmd_cases(args):
    ent, status, growth = load_entries(args)
    sid_list, Z, _, visits, M = build_embedding(ent)
    C, order = neighbor_table(M)
    idx = {s: i for i, s in enumerate(sid_list)}
    by_series_authors = (visits.groupby("series_id")["author_id"]
                         .apply(set).to_dict())

    for frag in EXEMPLARS:
        hits = [s for s in sid_list if frag in s]
        if not hits:
            continue
        sid = hits[0]
        i = idx[sid]
        dead = "DEAD" if status.get(sid) == "dead" else "alive"
        print(f"\n{sid}  [{dead}]")
        for j in order[i]:
            other = sid_list[j]
            shared = len(by_series_authors[sid] & by_series_authors[other])
            od = "DEAD" if status.get(other) == "dead" else "alive"
            print(f"  cos {C[i, j]:.2f}  shared {shared:<4} "
                  f"{other[:52]:<53} [{od}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["embed", "migrate", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    args = ap.parse_args(argv)
    return {"embed": cmd_embed, "migrate": cmd_migrate,
            "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
