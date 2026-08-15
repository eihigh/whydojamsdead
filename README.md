# whydojamsdead

Testing the hypothesis that **game jams die because the games don't get played**.

The claim as stated isn't testable — neither "played" nor "died" is observable.
This repo pins both to measurable proxies, then tries hard to break the
resulting association before believing it.

## The hypothesis, decomposed

The claim is really a causal chain:

> submissions go unplayed → authors don't come back → the jam shrinks → it stops happening

Each link needs a different test, and they get progressively harder to fake:

| # | Link | Unit | Test |
|---|------|------|------|
| 1 | unplayed → shrinking | jam edition | does ratings-per-submission at edition *N* predict submission count at *N+1*, within series? |
| 2 | unplayed → author churn | **author** | does the number of ratings an author's entry received predict whether they submit again, holding score fixed? |
| 3 | shrinking → death | series | survival analysis on inter-edition gaps |

**Link 2 is the load-bearing one.** It's the only one where the treatment
varies *within* a single jam edition, so jam-level popularity can't explain it.
Everything else is easy to confound.

### Proxies

- **"played"** → `rating_count` on the entry. Downloads and views are visible
  only to the page owner, so this is the best public signal. It measures
  *rated*, not *played* — a systematic undercount, and entries can be played
  without being rated.
- **"died"** → the series held no further edition within `k ×` its own median
  inter-edition gap (`k=2` by default), and none is scheduled. Recent series
  are right-censored, not assumed alive forever.

## The confounders that will eat this study

Stated up front because they determine whether any result means anything.

**Jam popularity drives everything.** A jam nobody cares about has few ratings
*and* dies. The naive correlation is guaranteed and worthless. Link 2 is the
answer: compare authors *inside* the same edition, where jam-level popularity
is constant by construction.

**Quality confounds attention.** Good games get rated more *and* their authors
are more likely to be the type who returns. Controlling with the jam's own
score/rank is crude — the score is itself computed from the ratings — so this
control is directional, not clean. The stronger designs:

- itch's rating queue is karma-weighted and partly random, so ratings received
  contain a luck component orthogonal to quality
- ranked jams need a minimum rating count to be ranked at all — a regression
  discontinuity at that threshold compares authors who differ only in whether
  they got a rank

**Organiser burnout is the obvious rival explanation.** Jams plausibly stop
because the person running them got a job, burned out, or moved on — nothing to
do with whether the games were played. `build_series.py` tests this for free:
if a dead series' host kept running *other* jams afterwards, they dropped this
one deliberately; if they ran nothing at all, they simply left. If the second
case dominates, the hypothesis is largely dead and no amount of rating-count
analysis rescues it.

**Survivorship in the sample frame.** Jams whose pages were deleted never enter
the listing. The crawl covers what itch still serves; a Wayback comparison of
old listing snapshots would bound what's missing. Not implemented.

**The listing is not a stable ordering.** 420 pages × 50 cards yields 21,000
card slots but only 15,424 distinct jams — 26% are repeats across pages. The
listing reorders under the crawler, which means it can also *skip* jams that
shift from an unvisited page to a visited one. Page-by-page crawling therefore
gives an unknown-but-nonzero miss rate. If that matters for your estimate,
crawl by a stable sort key rather than by offset.

## Data

All of it is public and unauthenticated. `entries.json` / `results.json` are
undocumented endpoints that itch staff have publicly described as fine to
consume from scripts, while explicitly not guaranteeing the schema — so the
parsers fail soft rather than assume shape. `robots.txt` does not disallow
`/jam*` paths. Requests are serialised at 1/sec with a contact address in the
User-Agent, and every response is cached on disk so re-runs cost nothing.

| Source | Gives |
|---|---|
| `/jams/past?page=N` (~420 pages, ~21k jams) | slug, title, **host accounts**, end date, joined, submissions, ranked flag |
| `/jam/{slug}` | numeric jam id, start / submission-end / **voting-end** dates |
| `/jam/{id}/entries.json` | per submission: author id, created_at, `rating_count`, `coolness` |
| `/jam/{id}/results.json` | rank, per-criterion scores, rating counts |

Two things worth knowing before trusting a column:

- listing counters are abbreviated above ~10k (`37k`), so `joined` is
  ±2 significant digits at the top end. `submissions` is exact in the range
  that matters. Both carry an `*_approx` flag.
- `results.json` can list *more* rows than `entries.json` for the same jam
  (7328 vs 7259 for GMTK 2024), so join on `game_id`, never on row position.

`entries.json` is a few MB for a large jam. Pulling the whole population is
tens of GB and many hours; pull the jams you need.

## Pipeline

```bash
python3 -m jamdata.scrape_jam_list                       # -> data/jams.csv
python3 -m jamdata.scrape_jam_pages --min-submissions 10 # -> data/jam_pages.csv
python3 -m jamdata.scrape_entries                        # -> data/entries.csv, data/results.csv
python3 -m jamdata.build_series                          # -> data/series.csv, data/editions.csv
python3 -m jamdata.build_panel                           # -> data/panel.csv
python3 -m jamdata.analyze series
python3 -m jamdata.analyze panel
```

Stdlib only, no dependencies. Every stage is resumable and re-reads its cache.
Fitting the actual models (discrete-time logit, Cox, RDD) needs
`pip install pandas statsmodels lifelines` and is not in here — `analyze.py`
only checks whether the association survives stratification by jam size and
score, which is the cheap way to find out if there's anything to model.

## What the jam-level data says so far

Snapshot 2026-08-16, `k=2`, 15,424 past jams → 10,250 series.

**Most jams are not a series at all.** 92.6% never reached a third edition. The
hypothesis is framed around jams that decline and stop, but the modal outcome
on itch is a single event that was never intended to repeat. Only 737 series
have enough history to have a death to explain.

**Among those, deaths split about evenly with organiser exits.**

| Dead series (368) | n | share |
|---|---|---|
| organiser ran other jams afterwards — this jam was dropped | 181 | 49.2% |
| organiser ran no further jam at all | 187 | 50.8% |

Half of all deaths coincide with the organiser leaving itch's jam scene
entirely (median 756 days of silence since their last jam of any kind). For
those, "the games weren't played" cannot be the operative cause — nothing
about the submissions explains an organiser who stopped running everything.
The hypothesis has at most the other half to work with, and even there
"dropped this jam" is consistent with plain loss of interest.

**Dying series are smaller at the end** — median 8 submissions in the final
edition vs 20 for series still alive. Directionally consistent with the
hypothesis and equally consistent with "small jams die", which is why the
participant-level test matters.

### Caveat that changed the numbers

An earlier version keyed series on the exact host string. Co-hosts get added
and reordered between editions, which split Trijam into three series, Brackeys
into 14 one-offs, and manufactured deaths for series that never stopped. The
union-find grouping fixed it — and moved the organiser-exit share from 58% to
50.8%. Any result here is highly sensitive to how editions are grouped; check
`data/series.csv` against jams you know before trusting a number.

## Status

Jam-level collection and series/death classification: **done, results above.**
Participant-level panel (link 2, the load-bearing test): pipeline built,
running on a pilot of Godot Wild Jam + Brackeys + GMTK. **No causal claim is
supported yet** — nothing here separates attention from quality.
