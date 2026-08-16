"""The person-level mechanism, re-tested: does being played keep you in?

Requires: pip install numpy pandas scipy scikit-learn statsmodels

The founding hypothesis says jams die because people are not played.
Its person-level half is: an author who goes unplayed leaves. This
module tests that with the same instrument the venue side got -- a
discrete-time exit hazard:

    row      = one appearance (author x jam), authors with >= 2
               appearances in the sampled series frame
    exit     = no further appearance within --horizon days (default
               365; rows within horizon of the snapshot are excluded)
    recv     = within-jam percentile of ratings received
    give     = within-jam percentile of coolness (ratings given)

The primary decomposition is EXPANDING (past-only): _pb = the author's
mean over their earlier rows (experience so far), _pw = this row minus
that (the surprise). A full-sample Mundlak (_b/_w) is printed as a
cautionary comparison: its author mean includes future rows, which
mechanically flips recv_w above 1 because exit rows are career-final.
Controls: jam log-size, log appearance index; SE clustered by author.

Caveats: "exit" means exit from the sampled series frame, not from
itch; authors active only in unsampled one-off jams count as gone. A
365d horizon clips annual-cadence returns (GMTK's gap is ~356d);
--horizon 450 clears them and the conclusions hold.

Subcommands:

  exithazard -- fit and report odds ratios, both decompositions.
  cases      -- cross-level confrontation: per-venue mean predicted
                exit of its participants vs the venue's observed
                retention rate. These measure DIFFERENT things (venue
                loyalty vs ecosystem persistence) and empirically
                decouple (rho ~ -0.1, n.s.): a venue can be the
                ecosystem's terminal station and still be the venue
                people return to most.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from .models import _author_frame


HORIZON_DAYS = 365

EXEMPLARS = [
    "gmtk game jam", "brackeys", "godot wild", "zahranworrell::mini jam",
    "scorespace jam", "themed horror", "ebitengine", "autumn lisp",
]


def build_rows(args):
    df = _author_frame(args)  # aid, jid, sid, t, give, recv, give_p, recv_p, size
    df = df.dropna(subset=["give_p", "recv_p"])
    df = df.sort_values(["aid", "t"])
    napp = df.groupby("aid")["jid"].transform("size")
    df = df[napp >= 2].copy()

    nxt = df.groupby("aid")["t"].shift(-1)
    wait = (nxt - df["t"]).dt.days
    h = args.horizon
    df["exit"] = ((wait.isna()) | (wait > h)).astype(int)
    snapshot = df["t"].max()
    df = df[df["t"] <= snapshot - pd.Timedelta(days=h)]

    df["logsize"] = np.log10(df["size"].clip(lower=2))
    df["k"] = df.groupby("aid").cumcount()
    df["logk"] = np.log10(1 + df["k"])
    # full-sample Mundlak: mean over ALL of the author's rows (leaks the
    # future -- kept only as the cautionary comparison, see cmd_exithazard)
    for c in ("recv_p", "give_p"):
        m = df.groupby("aid")[c].transform("mean")
        df[c.replace("_p", "") + "_b"] = m
        df[c.replace("_p", "") + "_w"] = df[c] - m
    # expanding decomposition: experience so far / surprise vs it. Past-only,
    # so exit rows cannot contaminate their own baseline.
    for c in ("recv_p", "give_p"):
        past = df.groupby("aid")[c].transform(
            lambda s: s.expanding().mean().shift(1))
        df[c.replace("_p", "") + "_pb"] = past
        df[c.replace("_p", "") + "_pw"] = df[c] - past
    return df


FORMULA_SURPRISE = ("exit ~ recv_pb + recv_pw + give_pb + give_pw"
                    " + logsize + logk")
FORMULA_MUNDLAK = ("exit ~ recv_b + recv_w + give_b + give_w"
                   " + logsize + logk")


def fit(df, formula=FORMULA_SURPRISE):
    import statsmodels.formula.api as smf
    d = df.dropna(subset=["recv_pb"]) if "_pb" in formula else df
    return smf.logit(formula, data=d).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": d["aid"]})


def show(m, label):
    orr, ci, pv = np.exp(m.params), np.exp(m.conf_int()), m.pvalues
    print(f"\n{label}")
    for name in m.params.index:
        star = " *" if pv[name] < 0.05 else ""
        print(f"  {name:<10} OR {orr[name]:.3f}  [{ci.loc[name, 0]:.3f}, "
              f"{ci.loc[name, 1]:.3f}]  p={pv[name]:.4f}{star}")


def cmd_exithazard(args):
    df = build_rows(args)
    print(f"appearance rows: {len(df):,} from {df.aid.nunique():,} repeat "
          f"authors; exit rate {df['exit'].mean():.1%} "
          f"(horizon {args.horizon}d)")

    m = fit(df, FORMULA_SURPRISE)
    show(m, "primary: expanding decomposition (odds ratios, SE by author)\n"
            "  _pb = experience so far, _pw = this edition's surprise vs it")
    print("\nrecv/give are within-jam percentiles in [0,1]: the OR is the")
    print("odds multiplier going from the jam's least- to most-played entry.")

    m2 = fit(df, FORMULA_MUNDLAK)
    show(m2, "cautionary: full-sample Mundlak (author mean includes FUTURE rows)")
    print("\nThe Mundlak recv_w flips above 1. That is leakage, not psychology:")
    print("the all-rows mean makes deviations depend on where in the career a")
    print("row sits, and exit rows are disproportionately career-final. The")
    print("expanding model is the one to read.")


def cmd_cases(args):
    from scipy.stats import spearmanr

    df = build_rows(args)
    m = fit(df)
    df["p"] = m.predict(df)

    flows = pd.read_csv(args.flows)
    ret = (flows.dropna(subset=["retention_rate"])
           .groupby("series_id")["retention_rate"].median())
    per = df.groupby("sid").agg(n=("aid", "size"), pexit=("p", "mean"))
    per = per[per["n"] >= 200].join(ret.rename("ret"), how="inner")
    rho, pv = spearmanr(per["pexit"], per["ret"])
    print(f"cross-level check over {len(per)} venues (>=200 appearance rows):")
    print(f"  venue mean predicted author-exit vs observed venue retention: "
          f"rho {rho:+.3f} (p={pv:.2g})")
    print("  A null here is a finding, not a failure: venue retention is")
    print("  same-venue loyalty, the author model measures ecosystem")
    print("  persistence. GMTK maximizes both predicted exit (it draws the")
    print("  most ecosystem-transient crowd) and same-venue return.")

    print("\nnamed venues:")
    print(f"  {'venue':<44} {'pexit':>6} {'ret':>6}")
    for frag in EXEMPLARS:
        hit = per[per.index.str.contains(frag, regex=False)]
        if hit.empty:
            continue
        r = hit.iloc[0]
        print(f"  {hit.index[0][:43]:<44} {r['pexit']:6.1%} {r['ret']:6.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["exithazard", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--flows", default="data/flows.csv")
    ap.add_argument("--horizon", type=int, default=HORIZON_DAYS,
                    help="days without a new appearance that count as exit; "
                         "365 clips annual-cadence returns, 450 clears them")
    args = ap.parse_args(argv)
    return {"exithazard": cmd_exithazard, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
