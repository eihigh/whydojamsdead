"""How a relationship starts: does the first visit decide the second?

Requires: pip install numpy pandas scikit-learn statsmodels

The dyad clustering showed author-venue bonds range from home-base
loyalty to one-stop tourism. This module asks how a bond begins: on an
author's FIRST visit to a venue, does the experience -- how much they
were played, how much they played others -- predict ever coming back
to that venue?

    row      = (author, venue) first visit; first visit must be
               >= --horizon days before the snapshot so a return has
               room to happen
    return   = the author appears at the same venue again, ever
    recv_p   = within-jam percentile of ratings received on that visit
    give_p   = within-jam percentile of ratings given
    logk     = log10(1 + author's prior appearances anywhere)

The logit uses venue fixed effects (C(sid), venues with >= --min-first
first visits), so cadence, size, brand, and everything else stable
about the venue is absorbed; SE cluster by author. What is left is:
same venue, same stable appeal -- do the played first-timers convert
more than the ignored ones?

Subcommands:

  fit       -- the fixed-effects logit.
  reception -- how venues measurably treat their first-timers: rating
               parity vs the jam average (median within-jam recv
               percentile of first-timers; 0.50 = parity), first-timer
               zero-rating share vs returning visitors', first-timer
               giving participation, and the give->recv coupling among
               first-timers; cross-venue correlation of each with
               conversion. All cross-venue numbers are observational.
  cases     -- named venues: raw first-visit conversion, conversion in
               the bottom vs top recv quartile (the venue's "welcome
               gradient"), side by side with next-edition retention.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from .models import _author_frame


EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
    "trijam::trijam", "caveware::scream jam",
]


def build_first_visits(args):
    df = _author_frame(args).sort_values(["aid", "t"])
    df["k"] = df.groupby("aid").cumcount()
    snapshot = df["t"].max()

    n_later = df.groupby(["aid", "sid"])["jid"].transform("size")
    first = df.drop_duplicates(["aid", "sid"], keep="first").copy()
    first["ret"] = (n_later.loc[first.index] > 1).astype(int)
    first = first[first["t"] <= snapshot - pd.Timedelta(days=args.horizon)]
    # opportunity condition: a return is only possible if the venue held
    # another edition after this first visit. Without this, one-off and
    # already-dying venues post ~0% "conversion" that measures their own
    # schedule, not their pull on first-timers.
    venue_last = df.groupby("sid")["t"].max()
    first = first[first["t"] < venue_last.reindex(first["sid"]).to_numpy()]
    first = first.dropna(subset=["recv_p", "give_p"])
    first["logk"] = np.log10(1 + first["k"])

    big = first.groupby("sid")["aid"].transform("size") >= args.min_first
    return first[big].copy()


def cmd_fit(args):
    import statsmodels.formula.api as smf

    first = build_first_visits(args)
    print(f"first visits: {len(first):,} across {first.sid.nunique()} venues "
          f"(>= {args.min_first} first visits each); "
          f"conversion {first.ret.mean():.1%}")

    m = smf.logit("ret ~ recv_p + give_p + logk + C(sid)", data=first).fit(
        disp=0, method="lbfgs", maxiter=2000,
        cov_type="cluster", cov_kwds={"groups": first["aid"]})
    if not m.mle_retvals.get("converged", True):
        raise RuntimeError("logit did not converge; do not read these numbers")
    orr, ci, pv = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    print("\nvenue-fixed-effects logit, odds ratios (SE by author):")
    for name in ("recv_p", "give_p", "logk"):
        star = " *" if pv[name] < 0.05 else ""
        print(f"  {name:<8} OR {orr[name]:.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={pv[name]:.4f}{star}")
    print("\nrecv_p/give_p are percentiles in [0,1]: the OR spans the jam's")
    print("least- to most-played first-timer, same venue held fixed.")


def cmd_reception(args):
    from scipy.stats import spearmanr

    df = _author_frame(args).sort_values(["aid", "t"])
    df["k"] = df.groupby("aid").cumcount()
    first_k = df.groupby(["aid", "sid"])["t"].transform("min")
    df["is_first"] = df["t"] == first_k

    first = build_first_visits(args)
    keep = first.groupby("sid").size()
    keep = keep[keep >= args.min_first].index
    sub = df[df["sid"].isin(keep)].dropna(subset=["recv_p", "give_p"])
    fr = sub[sub["is_first"]]
    vt = sub[~sub["is_first"]]

    print("ecosystem-wide reception of venue-first-timers "
          f"({len(fr):,} first visits, {len(vt):,} returning visits):")
    print(f"  first-timer recv percentile median {fr['recv_p'].median():.2f} "
          f"(0.50 = parity with the jam average)")
    print(f"  zero ratings received: first-timers "
          f"{(fr['recv'] == 0).mean():.1%} vs returning "
          f"{(vt['recv'] == 0).mean():.1%}")
    print(f"  gave zero ratings:     first-timers "
          f"{(fr['give'] == 0).mean():.1%} vs returning "
          f"{(vt['give'] == 0).mean():.1%}")

    per = pd.DataFrame({
        "n_first": fr.groupby("sid").size(),
        "parity": fr.groupby("sid")["recv_p"].median(),
        "zero_new": fr.groupby("sid").apply(
            lambda g: (g["recv"] == 0).mean(), include_groups=False),
        "zero_vet": vt.groupby("sid").apply(
            lambda g: (g["recv"] == 0).mean(), include_groups=False),
        "give_new": fr.groupby("sid")["give_p"].median(),
        "gave0_new": fr.groupby("sid").apply(
            lambda g: (g["give"] == 0).mean(), include_groups=False),
        "coupling": fr.groupby("sid").apply(
            lambda g: spearmanr(g["give_p"], g["recv_p"])[0]
            if len(g) >= 50 else np.nan, include_groups=False),
        "logsize": np.log10(fr.groupby("sid")["size"].median()),
    })
    per["conv"] = first.groupby("sid")["ret"].mean()
    per = per.dropna(subset=["conv", "coupling"])
    print(f"\nvenues with >= {args.min_first} first visits and coupling "
          f"estimable: {len(per)}")

    print("\ncross-venue correlates of first-visit conversion "
          "(spearman; observational):")
    for c in ("parity", "zero_new", "give_new", "gave0_new", "coupling",
              "logsize"):
        rho, p = spearmanr(per[c], per["conv"])
        star = " *" if p < 0.05 else ""
        print(f"  {c:<9} rho {rho:+.3f}  (p={p:.4f}){star}")

    print("\ntop-8 vs bottom-8 converting venues (medians):")
    ordered = per.sort_values("conv", ascending=False)
    for label, g in [("top", ordered.head(8)), ("bottom", ordered.tail(8))]:
        print(f"  {label:<6} conv {g['conv'].median():5.1%}  "
              f"parity {g['parity'].median():.2f}  "
              f"zero_new {g['zero_new'].median():5.1%}  "
              f"give_new {g['give_new'].median():.2f}  "
              f"gave0 {g['gave0_new'].median():5.1%}  "
              f"coupling {g['coupling'].median():+.2f}")
    print("\nnamed venues:")
    print(f"  {'venue':<34} {'conv':>6} {'parity':>6} {'zero_new':>8} "
          f"{'gave0':>6} {'coupling':>8}")
    for frag in EXEMPLARS:
        hits = [s for s in per.index if frag in s]
        if not hits:
            continue
        sid = max(hits, key=lambda s: per.loc[s, "n_first"])
        r = per.loc[sid]
        print(f"  {sid.split('::', 1)[1][:33]:<34} {r['conv']:>6.1%} "
              f"{r['parity']:>6.2f} {r['zero_new']:>8.1%} "
              f"{r['gave0_new']:>6.1%} {r['coupling']:>+8.2f}")


def cmd_cases(args):
    first = build_first_visits(args)
    flows = pd.read_csv(args.flows)
    ret = (flows.dropna(subset=["retention_rate"])
           .groupby("series_id")["retention_rate"].median())

    per = first.groupby("sid").agg(n=("ret", "size"), conv=("ret", "mean"))
    q = first.groupby("sid")["recv_p"].transform(
        lambda s: pd.qcut(s, 4, labels=False, duplicates="drop"))
    lo = first[q == 0].groupby("sid")["ret"].mean()
    hi = first[q == 3].groupby("sid")["ret"].mean()
    per["conv_q1"] = lo
    per["conv_q4"] = hi
    per["welcome_gradient"] = per["conv_q4"] - per["conv_q1"]
    per = per.join(ret.rename("edition_ret"), how="left")

    print("venues ranked by first-visit conversion (n >= 500):")
    top = per[per["n"] >= 500].sort_values("conv", ascending=False)
    for sid, r in top.head(8).iterrows():
        print(f"  conv {r['conv']:5.1%}  grad {r['welcome_gradient']:+.2f}  "
              f"n={r['n']:<6.0f} {sid.split('::', 1)[1][:36]}")
    print("  ...")
    for sid, r in top.tail(4).iterrows():
        print(f"  conv {r['conv']:5.1%}  grad {r['welcome_gradient']:+.2f}  "
              f"n={r['n']:<6.0f} {sid.split('::', 1)[1][:36]}")

    print("\nnamed venues (conv | q1->q4 conversion | edition retention):")
    for frag in EXEMPLARS:
        hits = [s for s in per.index if frag in s]
        if not hits:
            continue
        sid = max(hits, key=lambda s: per.loc[s, "n"])
        r = per.loc[sid]
        er = f"{r['edition_ret']:.1%}" if pd.notna(r["edition_ret"]) else "--"
        print(f"  {sid.split('::', 1)[1][:34]:<35} conv {r['conv']:5.1%}  "
              f"q1 {r['conv_q1']:5.1%} -> q4 {r['conv_q4']:5.1%}   ret {er}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "reception", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--horizon", type=int, default=450)
    ap.add_argument("--min-first", type=int, default=100)
    args = ap.parse_args(argv)
    return {"fit": cmd_fit, "reception": cmd_reception,
            "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
