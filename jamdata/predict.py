"""Is death predictable at all? Out-of-sample, early features only.

Requires: pip install numpy pandas scikit-learn

Every association module asks "does X correlate with death". This one
asks the harder aggregate question: given only a series' EARLY history
(its first half of editions), how well can eventual death be predicted
out-of-sample -- and which features carry that performance?

Features per series, computed on editions 0..floor(T/2)-1 only:

    ret_early      median retention rate into first-half editions
    size_early     median log10 platform-adjusted size
    slope_early    OLS slope of log size over the first half
    gap_early      median log10 gap days
    gapcv_early    coefficient of variation of first-half gaps
    cohort_early   median cohort_ratio (has_voting editions)
    closure_early  median closure
    inflow_early   median log10(1 + newcomers)

Outcome: the series is judged dead. Series need >= 4 editions so the
first half holds >= 2. The death label itself is cadence-biased (slow
series get detected late); gap_early partially absorbs that, so treat
its importance as part artifact.

Subcommands:

  auc   -- 5-fold out-of-fold AUC / Brier for logistic and gradient
           boosting; feature-set comparison (all / retention only /
           all minus retention) and leave-one-feature-out ablation.
  cases -- out-of-fold predicted death probabilities: the surprises.
           Living series the model condemns, dead series it cleared,
           and the exemplars.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import features
from .trajectory import year_medians


MIN_EDITIONS = 4

EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
]

FEATS = ["ret_early", "size_early", "slope_early", "gap_early",
         "gapcv_early", "cohort_early", "closure_early", "inflow_early"]


def build_frame(args):
    eds = pd.read_csv(args.editions)
    growth = pd.read_csv(args.growth)
    flows = pd.read_csv(args.flows)
    met = pd.read_csv(args.metrics)
    ym = year_medians(args.jams)

    eds["t"] = eds["ended_at"].map(features.parse_ts)
    eds = eds.dropna(subset=["t"]).sort_values(["series_id", "edition_index"])
    eds["year"] = [t.year for t in eds["t"]]
    eds["lr"] = np.log10(
        pd.to_numeric(eds["submissions"], errors="coerce").clip(lower=1)
        / eds["year"].map(ym))
    eds = eds.merge(flows[["series_id", "edition_index", "retention_rate",
                           "newcomers"]],
                    on=["series_id", "edition_index"], how="left")
    eds = eds.merge(met[["series_id", "edition_index", "cohort_ratio",
                         "closure", "has_voting"]],
                    on=["series_id", "edition_index"], how="left")
    eds.loc[eds["has_voting"] == 0, ["cohort_ratio", "closure"]] = np.nan

    status = growth.set_index("series_id")["status"]
    rows = []
    for sid, g in eds.groupby("series_id"):
        if len(g) < MIN_EDITIONS or sid not in status.index:
            continue
        h = len(g) // 2
        early = g.iloc[:h]
        gaps = early["t"].diff().dt.days.dropna()
        lr = early["lr"].to_numpy()
        slope = (np.polyfit(np.arange(len(lr)), lr, 1)[0]
                 if len(lr) >= 2 and np.isfinite(lr).all() else np.nan)
        rows.append(dict(
            sid=sid,
            dead=1 if status[sid] == "dead" else 0,
            ret_early=early["retention_rate"].median() * 10,
            size_early=np.nanmedian(lr),
            slope_early=slope,
            gap_early=np.log10(max(float(gaps.median()), 1.0))
            if len(gaps) else np.nan,
            gapcv_early=float(gaps.std() / gaps.mean())
            if len(gaps) >= 2 and gaps.mean() > 0 else np.nan,
            cohort_early=early["cohort_ratio"].median(),
            closure_early=early["closure"].median(),
            inflow_early=np.log10(1 + early["newcomers"].median()),
        ))
    df = pd.DataFrame(rows).dropna(subset=["ret_early"])
    return df


def oof_probs(df, cols, model, seed=0):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    X = df[cols].to_numpy()
    y = df["dead"].to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    if model == "logit":
        est = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=1000))
    else:
        est = HistGradientBoostingClassifier(
            max_iter=200, max_depth=3, learning_rate=0.1, random_state=seed)
    p = cross_val_predict(est, X, y, cv=cv, method="predict_proba")[:, 1]
    return p, y


def auc_of(df, cols, model, seeds=(0, 1, 2, 3, 4)):
    from sklearn.metrics import roc_auc_score, brier_score_loss
    aucs, briers = [], []
    for s in seeds:
        p, y = oof_probs(df, cols, model, seed=s)
        aucs.append(roc_auc_score(y, p))
        briers.append(brier_score_loss(y, p))
    return np.mean(aucs), np.std(aucs), np.mean(briers)


def cmd_auc(args):
    df = build_frame(args)
    print(f"series with >= {MIN_EDITIONS} editions: {len(df)} "
          f"(dead {df.dead.mean():.0%}; base-rate Brier "
          f"{(df.dead.mean() * (1 - df.dead.mean())):.3f})")

    for model in ("logit", "hgb"):
        a, sd, b = auc_of(df, FEATS, model)
        print(f"\n{model}: OOF AUC {a:.3f} +/- {sd:.3f} (5 seeds), Brier {b:.3f}")

    print("\nfeature-set comparison (logit):")
    for label, cols in [("all", FEATS),
                        ("ret_early only", ["ret_early"]),
                        ("all minus ret", [c for c in FEATS if c != "ret_early"]),
                        ("cadence only (gap, gapcv)", ["gap_early", "gapcv_early"]),
                        ("all minus cadence",
                         [c for c in FEATS if c not in ("gap_early", "gapcv_early")])]:
        a, sd, _ = auc_of(df, cols, "logit")
        print(f"  {label:<28} AUC {a:.3f} +/- {sd:.3f}")

    print("\nleave-one-feature-out ablation (logit, AUC drop):")
    base, _, _ = auc_of(df, FEATS, "logit")
    drops = []
    for c in FEATS:
        a, _, _ = auc_of(df, [x for x in FEATS if x != c], "logit")
        drops.append((base - a, c))
    for d, c in sorted(drops, reverse=True):
        print(f"  -{c:<16} {d:+.3f}")

    print("\nCeiling reading: an AUC in the 0.6s means most of death is")
    print("invisible to early observables -- consistent with the hazard's")
    print("cold-death finding (organizer exit, not participant decay).")


def cmd_cases(args):
    df = build_frame(args)
    p, y = oof_probs(df, FEATS, "logit", seed=0)
    df = df.assign(p=p)

    print("living series the model condemns (highest OOF death prob):")
    for _, r in df[df.dead == 0].nlargest(7, "p").iterrows():
        print(f"  {r['p']:.2f}  {r['sid'][:56]}")
    print("\ndead series the model cleared (lowest OOF death prob):")
    for _, r in df[df.dead == 1].nsmallest(7, "p").iterrows():
        print(f"  {r['p']:.2f}  {r['sid'][:56]}")

    print("\nexemplars:")
    for frag in EXEMPLARS:
        hit = df[df["sid"].str.contains(frag, regex=False)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        dead = "DEAD" if r.dead else "alive"
        print(f"  {r['p']:.2f}  {r['sid'][:52]:<53} [{dead}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["auc", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--growth", default="data/growth.csv")
    ap.add_argument("--metrics", default="data/edition_metrics.csv")
    ap.add_argument("--jams", default="data/jams.csv")
    args = ap.parse_args(argv)
    return {"auc": cmd_auc, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
