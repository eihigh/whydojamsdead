"""Edition-level dynamics: does decline precede death, or is death a level?

Requires: pip install numpy pandas statsmodels

The series-level hazard in jamdata.models controls covariates as one
number per series, so it can only say "series with low retention die".
This module rebuilds the discrete-time hazard at edition level with a
Mundlak (within-between) decomposition of each time-varying covariate:

    x_between  the series' mean over its risk rows  (stable level)
    x_within   this edition's deviation from that mean (recent change)

If death is a property, the between terms carry the signal. If series
visibly decay before dying, the within terms do. Both can be true.

Covariates per (series, edition t >= 1) transition row:

    ret       retention rate INTO edition t (flows)
    dlogn     log10(n_t / n_{t-1}) size change
    loggap    log10(days since previous edition)  -- cadence stretching
    cohort    cohort_ratio of edition t (edition_metrics, subset B)
    logn      log10(n_t), edition_index

Event = edition t is the final edition of a series judged dead; the
censored final edition of a living series contributes no risk row.

Subcommands:

  tvhazard -- fit model A (flows coverage) and model B (+ cohort terms
              on the metrics subset); odds ratios, clustered SE.
  cases    -- fit model A, then print per-edition fitted hazard paths
              for exemplar series and the top at-risk living series,
              with the terms that drive their current hazard.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import features


EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
]


def build_panel(args):
    eds = pd.read_csv(args.editions)
    growth = pd.read_csv(args.growth)
    flows = pd.read_csv(args.flows)
    met = pd.read_csv(args.metrics)

    eds = eds.sort_values(["series_id", "edition_index"])
    eds["t"] = eds["ended_at"].map(features.parse_ts)
    eds = eds.dropna(subset=["t"])
    eds["logn"] = np.log10(eds["submissions"].clip(lower=1))
    g = eds.groupby("series_id")
    eds["dlogn"] = g["logn"].diff()
    prev_t = g["t"].shift()
    eds["gap_in"] = (eds["t"] - prev_t).dt.days.clip(lower=1)
    eds["loggap"] = np.log10(eds["gap_in"])

    df = eds.merge(
        flows[["series_id", "edition_index", "retention_rate"]],
        on=["series_id", "edition_index"], how="left",
    ).merge(
        met[["series_id", "edition_index", "cohort_ratio", "has_voting"]],
        on=["series_id", "edition_index"], how="left",
    ).merge(
        growth[["series_id", "status", "n_editions"]],
        on="series_id", how="inner",
    )
    df.loc[df["has_voting"] == 0, "cohort_ratio"] = np.nan

    df["last"] = df.groupby("series_id")["edition_index"].transform("max")
    df["dead"] = (df["status"] == "dead").astype(int)
    df["event"] = ((df["edition_index"] == df["last"]) & (df["dead"] == 1)).astype(int)
    # risk rows: transitions only (t>=1); censored final edition of a
    # living series drops out
    df = df[df["edition_index"] >= 1]
    df = df[~((df["edition_index"] == df["last"]) & (df["dead"] == 0))]
    df = df.dropna(subset=["retention_rate", "dlogn", "loggap"])
    df = df.rename(columns={"retention_rate": "ret"})
    # per +10pt retention, like models.hazard
    df["ret"] = df["ret"] * 10
    # log duration: a linear edition_index term lets a 190-edition series
    # buy itself an implausible e^-9 hazard discount
    df["logidx"] = np.log10(1 + df["edition_index"])
    return df


def mundlak(df, cols):
    for c in cols:
        m = df.groupby("series_id")[c].transform("mean")
        df[c + "_b"] = m
        df[c + "_w"] = df[c] - m
    return df


def fit(df, formula):
    import statsmodels.formula.api as smf
    return smf.logit(formula, data=df).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": df["series_id"]})


def show(m, label):
    orr, ci, p = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    print(f"\n{label}: odds ratios (SE clustered by series)")
    for name in m.params.index:
        star = " *" if p[name] < 0.05 else ""
        print(f"  {name:<14} OR {orr[name]:6.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={p[name]:.4f}{star}")


FORMULA_A = ("event ~ ret_b + ret_w + dlogn_b + dlogn_w + loggap_b + loggap_w"
             " + logn + logidx")
FORMULA_B = FORMULA_A + " + cohort_b + cohort_w"


def cmd_tvhazard(args):
    df = build_panel(args)
    df = mundlak(df, ["ret", "dlogn", "loggap"])
    print(f"model A rows: {len(df)}, series {df.series_id.nunique()}, "
          f"events {df.event.sum()}")
    mA = fit(df, FORMULA_A)
    show(mA, "A (within-between, flows coverage)")

    dfB = df.dropna(subset=["cohort_ratio"]).copy()
    dfB = dfB.rename(columns={"cohort_ratio": "cohort"})
    dfB = mundlak(dfB, ["cohort"])
    print(f"\nmodel B rows: {len(dfB)}, series {dfB.series_id.nunique()}, "
          f"events {dfB.event.sum()}")
    mB = fit(dfB, FORMULA_B)
    show(mB, "B (+ cohort_ratio, metrics subset)")

    print("\nReading: *_b = stable series level, *_w = this edition's deviation")
    print("from the series' own norm. ret per +10pt; dlogn/loggap in log10.")


def cmd_cases(args):
    df = build_panel(args)
    df = mundlak(df, ["ret", "dlogn", "loggap"])
    m = fit(df, FORMULA_A)
    df["p"] = m.predict(df)

    terms = ["ret_b", "ret_w", "dlogn_b", "dlogn_w", "loggap_b", "loggap_w",
             "logn", "logidx"]

    def contribs(row):
        c = {t: m.params[t] * row[t] for t in terms}
        s = sorted(c.items(), key=lambda kv: -abs(kv[1]))
        return ", ".join(f"{k} {v:+.2f}" for k, v in s[:3])

    print("per-edition fitted hazard, exemplar series:")
    for frag in EXEMPLARS:
        sub = df[df["series_id"].str.contains(frag, regex=False)]
        if sub.empty:
            continue
        sid = sub["series_id"].iloc[0]
        sub = sub.sort_values("edition_index")
        path = " ".join(f"{p:.2f}" for p in sub["p"])
        dead = "DEAD" if sub["dead"].iloc[0] else "alive"
        print(f"\n  {sid[:52]}  [{dead}]")
        print(f"    hazard path (ed 1..): {path}")
        lastrow = sub.iloc[-1]
        print(f"    final-row drivers: {contribs(lastrow)}")

    # warned vs cold deaths: is the fitted hazard at the fatal transition
    # elevated over the series' own typical hazard?
    dead_final = df[(df["event"] == 1) & (df.groupby("series_id")["p"]
                                          .transform("size") >= 3)]
    med = df.groupby("series_id")["p"].median()
    ratio = (dead_final["p"].to_numpy()
             / med.reindex(dead_final["series_id"]).to_numpy())
    ratio = pd.Series(ratio).dropna()
    warned = (ratio >= 1.5).mean()
    cold = (ratio <= 1.0).mean()
    print(f"\ndeaths with visible precursor (final-row hazard >= 1.5x the")
    print(f"series' own median; series with >=3 risk rows): {warned:.0%} of "
          f"{len(ratio)}; at-or-below median (cold deaths): {cold:.0%}")
    print(f"final/median hazard ratio quartiles: "
          + ", ".join(f"{q:.2f}" for q in ratio.quantile([0.25, 0.5, 0.75])))

    # living series scored at their latest included transition
    live = df[df["dead"] == 0]
    latest = live.loc[live.groupby("series_id")["edition_index"].idxmax()]
    top = latest.nlargest(10, "p")
    print("\nhighest current hazard among living series:")
    for _, r in top.iterrows():
        print(f"  {r['p']:.2f}  {r['series_id'][:48]:<49} ed{int(r['edition_index'])}"
              f"  ({contribs(r)})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tvhazard", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    args = ap.parse_args(argv)
    return {"tvhazard": cmd_tvhazard, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
