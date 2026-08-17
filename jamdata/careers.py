"""The career arc: one person's whole path, debut to exit.

Requires: pip install numpy pandas scipy scikit-learn statsmodels

Every module so far looked at one step of a person's path (a
transition, a first visit, an exit row). This one keeps each author's
sequence intact and reads it end to end.

An appearance is one (author, jam) participation; a career is the
time-ordered sequence of appearances. Exit is observable only for
appearances at least --horizon days before the snapshot.

Career census (exhaustive, measurable predicates -- not fitted types):

    one-shot        L == 1 appearance
    loyalist        L >= 2, all at one venue
    homed wanderer  >= 2 venues, and some venue visited >= 2 times
    pure nomad      >= 2 venues, no venue ever repeated

Stage curves answer "what does appearance k feel like": the exit rate
after k, the exploration rate (next appearance is at a never-visited
venue), and the home-return rate, as functions of k.

Home = the venue an author visited most (ties: earliest reached).

Subcommands:

  arc   -- census, stage curves, home-formation timing (when in the
           career the eventual home first appears), and how careers
           end (at home or on an excursion; length of the coda after
           the last home visit).
  cases -- real sequences rendered as compressed venue strings: the
           longest careers, a typical homed wanderer, a pure nomad,
           and a core member of an island venue.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from .models import _author_frame


def load_careers(args):
    df = _author_frame(args)[["aid", "jid", "sid", "t"]]
    df = df.drop_duplicates(["aid", "jid"]).sort_values(["aid", "t"])
    df["k"] = df.groupby("aid").cumcount()
    snapshot = df["t"].max()
    df["observable"] = df["t"] <= snapshot - pd.Timedelta(days=args.horizon)

    g = df.groupby("aid")
    per = pd.DataFrame({
        "L": g.size(),
        "V": g["sid"].nunique(),
        "t_last": g["t"].max(),
    })
    per["last_observable"] = per["t_last"] <= snapshot - pd.Timedelta(
        days=args.horizon)

    counts = df.groupby(["aid", "sid"]).agg(n=("k", "size"),
                                            first_k=("k", "min"))
    counts = counts.sort_values(["n", "first_k"], ascending=[False, True])
    home = counts.reset_index().drop_duplicates("aid").set_index("aid")
    per["home"] = home["sid"]
    per["home_n"] = home["n"]
    per["home_first_k"] = home["first_k"]

    last_row = df.drop_duplicates("aid", keep="last").set_index("aid")
    per["ends_at_home"] = last_row["sid"] == per["home"]
    home_last_k = (df.merge(per[["home"]], left_on="aid", right_index=True)
                   .query("sid == home").groupby("aid")["k"].max())
    per["coda"] = (per["L"] - 1) - home_last_k
    return df, per


def cmd_arc(args):
    df, per = load_careers(args)
    print(f"authors: {len(per):,}; appearances: {len(df):,}")

    obs = per[per["last_observable"]]
    one = per["L"] == 1
    loyal = (per["L"] >= 2) & (per["V"] == 1)
    homed = (per["V"] >= 2) & (per["home_n"] >= 2)
    nomad = (per["V"] >= 2) & (per["home_n"] == 1)
    print("\ncareer census (share of authors; median appearances):")
    for name, m in [("one-shot", one), ("loyalist", loyal),
                    ("homed wanderer", homed), ("pure nomad", nomad)]:
        print(f"  {name:<15} {m.mean():>4.0%}  L med "
              f"{per.loc[m, 'L'].median():.0f}  "
              f"(of observable-ended: {m[obs.index].mean():.0%})")

    # stage curves
    print("\nstage curves (appearance index k, observable rows):")
    print(f"  {'k':>3} {'at-risk':>8} {'exit':>6} {'explore':>8} "
          f"{'go-home':>8} {'stay-put':>9}")
    d = df.merge(per[["home"]], left_on="aid", right_index=True)
    d["nxt_sid"] = d.groupby("aid")["sid"].shift(-1)
    seen = set()
    # exploration: next venue never visited before by this author
    d = d.sort_values(["aid", "k"])
    first_visit_k = d.groupby(["aid", "sid"])["k"].transform("min")
    d["is_first_here"] = d["k"] == first_visit_k
    nxt_first = d.groupby("aid")["is_first_here"].shift(-1)
    for k in list(range(0, 10)) + [14, 19, 29]:
        rows = d[(d["k"] == k) & d["observable"]]
        if len(rows) < 200:
            continue
        cont = rows["nxt_sid"].notna()
        explore = nxt_first[rows.index][cont]
        gohome = (rows["nxt_sid"] == rows["home"]) & cont
        stay = (rows["nxt_sid"] == rows["sid"]) & cont
        print(f"  {k + 1:>3} {len(rows):>8,} {1 - cont.mean():>6.0%} "
              f"{explore.mean():>8.0%} {gohome[cont].mean():>8.0%} "
              f"{stay[cont].mean():>9.0%}")
    print("  (explore/go-home/stay-put are shares of CONTINUING careers;")
    print("   go-home counts returns to the eventual most-visited venue)")

    h = per[homed]
    print(f"\nhome formation ({len(h):,} homed wanderers):")
    print(f"  eventual home first reached at appearance "
          f"{h['home_first_k'].median() + 1:.0f} (median); "
          f"by 2nd appearance: {(h['home_first_k'] <= 1).mean():.0%}, "
          f"by 3rd: {(h['home_first_k'] <= 2).mean():.0%}")
    print(f"  home holds {(h['home_n'] / h['L']).median():.0%} of the "
          f"career's appearances (median)")

    e = per[homed & per["last_observable"]]
    print(f"\nhow careers end ({len(e):,} homed wanderers, observable end):")
    print(f"  final appearance at home: {e['ends_at_home'].mean():.0%}")
    print(f"  coda after the last home visit: median "
          f"{e['coda'].median():.0f} appearances; "
          f"{(e['coda'] >= 3).mean():.0%} wander 3+ stops before vanishing")


def seq_string(df, aid, maxlen=12):
    s = df[df["aid"] == aid][["sid", "t"]]
    parts, prev, run = [], None, 0
    for sid in s["sid"]:
        name = sid.split("::", 1)[1][:16]
        if name == prev:
            run += 1
        else:
            if prev is not None:
                parts.append(f"{prev}x{run}" if run > 1 else prev)
            prev, run = name, 1
    parts.append(f"{prev}x{run}" if run > 1 else prev)
    y0, y1 = s["t"].min().year, s["t"].max().year
    body = " > ".join(parts[:maxlen]) + (" > ..." if len(parts) > maxlen else "")
    return f"[{y0}-{y1}] {body}"


def cmd_cases(args):
    df, per = load_careers(args)

    print("longest careers:")
    for aid in per.nlargest(3, "L").index:
        r = per.loc[aid]
        print(f"  L={r['L']:.0f} V={r['V']:.0f}  {seq_string(df, aid)}")

    homed = per[(per["V"] >= 2) & (per["home_n"] >= 2) &
                (per["L"].between(6, 10)) & per["last_observable"]]
    print("\ntypical homed wanderers (L 6-10):")
    for aid in homed.sample(3, random_state=0).index:
        r = per.loc[aid]
        print(f"  L={r['L']:.0f} V={r['V']:.0f} home={str(r['home']).split('::', 1)[1][:16]}"
              f"  {seq_string(df, aid)}")

    nomads = per[(per["home_n"] == 1) & (per["L"].between(6, 10)) &
                 per["last_observable"]]
    print("\npure nomads (L 6-10, never repeated a venue):")
    for aid in nomads.sample(3, random_state=0).index:
        r = per.loc[aid]
        print(f"  L={r['L']:.0f}  {seq_string(df, aid)}")

    core = per[(per["home"].astype(str).str.contains("ebitengine")) &
               (per["home_n"] >= 3)]
    print(f"\nebitengine core members (home visits >= 3): {len(core)}")
    for aid in core.nlargest(3, "home_n").index:
        r = per.loc[aid]
        print(f"  L={r['L']:.0f} V={r['V']:.0f}  {seq_string(df, aid)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["arc", "cases"])
    ap.add_argument("--editions", default="data/editions.csv")
    ap.add_argument("--entries", default="data/entries.csv")
    ap.add_argument("--jam-pages", default="data/jam_pages.csv")
    ap.add_argument("--horizon", type=int, default=450)
    args = ap.parse_args(argv)
    return {"arc": cmd_arc, "cases": cmd_cases}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
