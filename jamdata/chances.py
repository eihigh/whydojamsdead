"""Growth chances, decomposed: is the surge luck, and is the catch skill?

Requires: pip install numpy pandas scipy scikit-learn statsmodels

No level metric predicts growth (rho ~ 0, established twice). But
"growth is unpredictable" conflates two different claims:

    arrival  whether a venue GETS a newcomer surge
    catch    whether the venue KEEPS the people the surge brought

If arrival is exogenous (virality, a YouTuber's whim, a platform
feature) but catch varies with venue properties, then organizers have
no lever on luck yet a real lever on readiness -- and "growth is
random" is only half true.

Definitions (per series with the needed history):

    surge      edition e (>= 2) whose newcomers >= --mult x the median
               newcomers of the previous <= 3 editions, and >= --floor
               absolute. Detected from flows.csv.
    cohort     the authors whose FIRST appearance at this venue is
               edition e; their conversion = appearing again at e+1 or
               e+2 (editions that must exist, so cohorts near the
               snapshot drop out).
    catch gap  surge-cohort conversion minus the venue's own non-surge
               newcomer conversion (within-venue contrast).

Subcommands:

  surges -- arrival tests (per-edition logit on venue features;
            concentration vs a permutation null) and catch tests
            (within-venue gap; cross-venue moderators of surge
            conversion: the venue's normal conversion, floor p10,
            gini, cohort_ratio, size).
  cases  -- the largest surges by absolute newcomers, with their
            catch numbers, named.
"""

import argparse
import random
import sys

import numpy as np
import pandas as pd

from . import features


def edition_frame(args):
    jp = pd.read_csv(args.jam_pages, dtype=str)
    slug_to_id = jp.dropna(subset=["jam_id"]).set_index("slug")["jam_id"]
    eds = pd.read_csv(args.editions)
    eds["jam_id"] = eds["slug"].map(slug_to_id)
    eds["t"] = eds["ended_at"].map(features.parse_ts)
    eds = eds.dropna(subset=["jam_id", "t"])
    ent = pd.read_csv(args.entries, dtype=str, usecols=["jam_id", "author_id"])
    ent = ent.dropna(subset=["author_id"]).drop_duplicates()
    ent = ent.merge(eds[["jam_id", "series_id", "edition_index"]],
                    on="jam_id", how="inner")
    return eds, ent


def detect_surges(args):
    fl = pd.read_csv(args.flows).dropna(subset=["newcomers"])
    fl = fl.sort_values(["series_id", "edition_index"])
    base = (fl.groupby("series_id")["newcomers"]
            .transform(lambda s: s.shift(1).rolling(3, min_periods=1).median()))
    fl["base"] = base
    fl["surge"] = ((fl["edition_index"] >= 2)
                   & (fl["newcomers"] >= args.mult * fl["base"])
                   & (fl["newcomers"] >= args.floor)).astype(int)
    fl["eligible"] = (fl["edition_index"] >= 2) & fl["base"].notna()
    return fl


def cohort_conversion(args, eds, ent):
    """Per (series, edition): newcomer count and their 2-edition return."""
    ent = ent.copy()
    ent["edition_index"] = ent["edition_index"].astype(int)
    first = ent.groupby(["series_id", "author_id"])["edition_index"].min()
    ent = ent.join(first.rename("first_e"), on=["series_id", "author_id"])
    last_e = eds.groupby("series_id")["edition_index"].max()

    new = ent[ent["edition_index"] == ent["first_e"]]
    nxt = ent[["series_id", "author_id", "edition_index"]]
    ret = new.merge(nxt, on=["series_id", "author_id"], suffixes=("", "_r"))
    ret = ret[(ret["edition_index_r"] > ret["edition_index"])
              & (ret["edition_index_r"] <= ret["edition_index"] + 2)]
    came_back = set(zip(ret["series_id"], ret["author_id"]))
    new = new.assign(back=[(s, a) in came_back for s, a in
                           zip(new["series_id"], new["author_id"])])
    conv = new.groupby(["series_id", "edition_index"]).agg(
        n_new=("author_id", "size"), conv=("back", "mean")).reset_index()
    conv["max_e"] = conv["series_id"].map(last_e)
    conv = conv[conv["edition_index"] + 2 <= conv["max_e"]]
    return conv


def assemble(args):
    eds, ent = edition_frame(args)
    fl = detect_surges(args)
    conv = cohort_conversion(args, eds, ent)
    d = fl.merge(conv, on=["series_id", "edition_index"], how="inner")
    growth = pd.read_csv(args.growth).set_index("series_id")
    met = pd.read_csv(args.metrics)
    met_s = met[met["has_voting"] == 1].groupby("series_id").agg(
        p10=("p10", "median"), gini=("gini", "median"),
        zero=("zero_share", "median"), cohortr=("cohort_ratio", "median"))
    for c in ("retention", "median_submissions", "median_gap_days"):
        d[c] = pd.to_numeric(d["series_id"].map(growth[c]), errors="coerce")
    d["logsize"] = np.log10(d["median_submissions"])
    d["loggap"] = np.log10(d["median_gap_days"])
    d = d.join(met_s, on="series_id")
    return d


def cmd_surges(args):
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr

    d = assemble(args)
    el = d[d["eligible"]]
    print(f"eligible editions: {len(el):,} in "
          f"{el.series_id.nunique()} series; surges: {el.surge.sum()} "
          f"({el.surge.mean():.1%} of editions)")

    # ---- arrival: predictable?
    ela = el.dropna(subset=["cohortr", "p10", "gini", "retention",
                            "logsize", "loggap"]).copy()
    ela["ret10"] = ela["retention"] * 10
    m = smf.logit(
        "surge ~ ret10 + cohortr + p10 + gini + logsize + loggap"
        " + edition_index",
        data=ela).fit(disp=0, cov_type="cluster",
                      cov_kwds={"groups": ela["series_id"]})
    print("\narrival: per-edition surge logit on venue features "
          "(SE by series):")
    orr, pv = np.exp(m.params), m.pvalues
    for name in m.params.index:
        if name == "Intercept":
            continue
        star = " *" if pv[name] < 0.05 else ""
        print(f"  {name:<16} OR {orr[name]:.3f}  p={pv[name]:.3f}{star}")

    # concentration vs permutation null
    rng = random.Random(0)
    per_series = el.groupby("series_id")["surge"].agg(["sum", "size"])
    obs_multi = (per_series["sum"] >= 2).sum()
    flags = el["surge"].to_list()
    sizes = per_series["size"].to_list()
    null = []
    for _ in range(500):
        rng.shuffle(flags)
        i, cnt = 0, 0
        for s in sizes:
            if sum(flags[i:i + s]) >= 2:
                cnt += 1
            i += s
        null.append(cnt)
    print(f"\nconcentration: series with >= 2 surges: {obs_multi} observed "
          f"vs {np.mean(null):.1f} under permutation "
          f"(p={np.mean([n >= obs_multi for n in null]):.3f})")

    # ---- catch: within-venue gap and cross-venue moderators
    s = d[d["surge"] == 1]
    ns = d[(d["surge"] == 0) & d["eligible"]]
    norm = ns.groupby("series_id")["conv"].mean().rename("norm_conv")
    s = s.join(norm, on="series_id").dropna(subset=["norm_conv"])
    gap = s["conv"] - s["norm_conv"]
    print(f"\ncatch: surge cohorts with a within-venue baseline: {len(s)}")
    print(f"  surge-cohort conversion median {s['conv'].median():.1%} vs "
          f"venue's normal {s['norm_conv'].median():.1%} "
          f"(gap median {gap.median():+.1%}; "
          f"{(gap > 0).mean():.0%} of surges beat their own baseline)")

    print("\nmoderators of surge-cohort conversion (spearman):")
    for c in ("norm_conv", "p10", "zero", "gini", "cohortr", "retention",
              "logsize", "loggap", "n_new"):
        sub = s.dropna(subset=[c])
        rho, p = spearmanr(sub[c], sub["conv"])
        star = " *" if p < 0.05 else ""
        print(f"  {c:<10} rho {rho:+.3f}  (p={p:.3f}, n={len(sub)}){star}")


def cmd_cases(args):
    d = assemble(args)
    ns = d[(d["surge"] == 0) & d["eligible"]]
    norm = ns.groupby("series_id")["conv"].mean().rename("norm_conv")
    s = d[d["surge"] == 1].join(norm, on="series_id")
    top = s.nlargest(12, "newcomers")
    print("largest surges (newcomers vs trailing base; conv = surge-cohort "
          "2-edition return, norm = venue's usual):")
    for _, r in top.iterrows():
        nc = f"{r['norm_conv']:.0%}" if pd.notna(r["norm_conv"]) else "--"
        print(f"  {r['series_id'].split('::', 1)[1][:28]:<29} "
              f"ed{int(r['edition_index']):<4} {r['newcomers']:>6.0f} "
              f"(base {r['base']:>5.0f})  conv {r['conv']:.0%} vs {nc}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["surges", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    ap.add_argument("--mult", type=float, default=2.0)
    ap.add_argument("--floor", type=int, default=20)
    args = ap.parse_args(argv)
    return {"surges": cmd_surges, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
