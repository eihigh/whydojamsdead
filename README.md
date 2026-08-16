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

- ~~a regression discontinuity at the minimum-rating-count threshold for being
  ranked~~ — **checked, and the threshold is not in force in the data.** See
  "Why there is no regression discontinuity here" below.
- author fixed effects: compare each author only against themselves. This is
  what the project ended up using; it removes about 60% of the naive effect
  and leaves the rest intact.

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

## Measuring "played": the metric that breaks first

The obvious measure — mean ratings per submission — is not comparable across
jams, and reading it naively inverts the causal arrow.

A participant rates on the order of **10 entries** regardless of jam size
(median `given` across stratified-sample editions where size isn't the binding
constraint; p25 6.4, p75 13.5 — and see the warning about this constant below).
That single fact determines everything:

- **Small jam.** With 13 entries, a participant can rate at most 12. Mean
  ratings per entry is capped by the jam's own size, so it falls when the jam
  shrinks *even if everyone still rates everything*. Ratings-per-entry and
  participant count are the same variable wearing two hats.
- **Large jam.** The cap never binds. GMTK 2026 has `density` 0.002 purely
  because 10,365 entries exist — no attention collapse required.

So `per_entry` and `density` fail in opposite directions, and neither can pool
jams of different sizes. The column that can:

```
given        = sum(coolness) / n_entries      # entries the average participant rated
effort_ratio = given / min(n-1, TYPICAL_EFFORT)
cohort_ratio = given / median(given of same-year, same-size-bucket editions)
```

`effort_ratio` was the first attempt and it has a flaw: `TYPICAL_EFFORT` is a
single global constant, and it moved 13.6 → 12.0 → 10.2 as the sample widened,
dragging every value with it. It also hides that the platform trend is not
uniform — between 2022 and 2026 the 5–40 entry cohort fell 16% while the 401+
cohort was flat.

**`cohort_ratio` is the column to use.** It benchmarks each edition against
same-year same-size jams, is stable under resampling (median 1.00, p10 0.30,
p90 1.69 over 601 editions), and turns "ratings fell" into the question that
matters: did this jam fall *relative to comparable jams*, or *with* them?

Also computed per edition: `closure` (share of ratings coming from inside the
jam — 1.0 is a closed loop with no outside audience), `zero_share`, `p10`, and
`gini` of attention. The mean is the wrong summary for a hypothesis about
neglected entries; `zero_share` and `p10` are the literal reading.

### Worked case: Ebitengine Game Jam

| year | subs | per_entry | density | given | **effort_ratio** | closure | p10 |
|---|---|---|---|---|---|---|---|
| 2022 | 22 | 15.1 | 0.72 | 13.0 | 0.65 | 0.86 | 11 |
| 2023 | 17 | 11.8 | 0.74 | 11.4 | 0.71 | 0.97 | 9 |
| 2024 | 13 | 9.8 | 0.81 | 9.7 | **0.81** | 0.99 | 9 |
| 2025 | 14 | 7.6 | 0.58 | 7.6 | 0.58 | 1.00 | 6 |
| 2026 | 13 | 6.5 | 0.54 | 6.2 | **0.52** | 0.96 | 5 |

Ratings per entry fell 15.1 → 6.5, which looks like the hypothesis confirming
itself. It isn't, for 2022–2024: effort *rose* over that stretch (0.65 → 0.81).
The jam shrank and the arithmetic followed.

Benchmarked against same-year jams of the same size, the story changes again —
and this supersedes an earlier reading of this table as a break in 2025:

| year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| `cohort_ratio` | **1.99** | 1.73 | 1.67 | 1.57 | **1.13** |

Not a break. A monotone four-year regression to the mean. Ebitengine was an
exceptionally engaged small jam — twice the mutual-rating rate of a typical
jam its size — and is now an ordinary one. The unusual year was 2022, not
2026. Its cohort also fell 16% over the same window, so roughly a third of the
−52% drop in `given` is the small-jam trend and the rest is losing its
exceptional status.

Two further facts the mean hides, **specific to this jam and not general** —
across the stratified sample 22% of editions do have at least one unrated
entry, up to 31%: `zero_share` is 0.0% in all five years
(minimum ratings 5–11, nobody went unplayed), and `closure` runs 0.86–1.00, so
essentially every rating comes from another entrant. This jam has no outside
audience at all, which is why its per-entry ratings track its size so tightly.

## Sampling for a broad run

`select_sample.py` builds the two frames, and both exclude unranked jams (no
voting round, so ratings are structurally zero) and jams that ended within
`--settle-days` (60) of the snapshot — **voting may still be open, and
including them manufactures exactly the recent-decline artifact the hypothesis
predicts.**

| frame | jams | cost | answers |
|---|---|---|---|
| `--mode series --min-editions 4` | 2,332 (223 series: 106 dead, 111 censored) | ~4 h | does a jam's own rating effort fall before it dies? |
| `--mode baseline --per-cell 12` | 605 across year × size strata | ~30 min | is effort_ratio drifting down platform-wide anyway? |

The baseline is not optional. Without it, no single jam's decline means
anything.

## Pipeline

```bash
python3 -m jamdata.scrape_jam_list                        # -> data/jams.csv
python3 -m jamdata.build_series --snapshot 2026-08-16     # -> data/series.csv, data/editions.csv

python3 -m jamdata.select_sample --mode baseline --per-cell 12 --out data/sample_baseline.txt
python3 -m jamdata.scrape_jam_pages --slug-file data/sample_baseline.txt --min-submissions 0
python3 -m jamdata.scrape_entries                         # -> data/entries.csv, data/results.csv

python3 -m jamdata.rating_metrics                         # -> data/edition_metrics.csv
python3 -m jamdata.build_panel                            # -> data/panel.csv
python3 -m jamdata.analyze series
python3 -m jamdata.analyze ratings
python3 -m jamdata.analyze panel
```

`analyze ratings` prints the calibration for `TYPICAL_EFFORT` first — check it
against the constant in `rating_metrics.py` and re-run if the sample moved it,
since every `effort_ratio` scales with that number.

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

## The core result: a trait, not a trajectory

The hypothesis is a claim about *change* — jams stop being played, and then
they die. Two tests separate that from a claim about *level*. Series with at
least 4 measured editions, permutation test at 20,000 resamples, each edition
benchmarked against same-year same-size jams:

| test | dead (97) | surviving (100) | difference | p |
|---|---|---|---|---|
| change in `cohort_ratio`, first half → second half | −0.022 | +0.060 | −0.081 | **0.057** |
| `cohort_ratio` at the final observed edition | 0.83 | 1.20 | −0.368 | **0.0013** |

**The trajectory does not clear the bar.** Dying jams decline slightly and
surviving ones rise slightly, but at p=0.057 on 197 series this does not
establish the decay the hypothesis predicts. Note the direction is the
predicted one and the p-value moved from 0.227 to 0.057 when the sample grew
from 159 series to 197 — a small real decline is more plausible than the
first pass suggested, and is not something this data can confirm or dismiss.

**The level is.** Jams that die sit ~25% below comparable jams in how much
their participants rate each other, and they were already there. Not a size
artifact — the gap holds inside single size buckets:

| size bucket | dead | surviving |
|---|---|---|
| 5–40 entries | 0.92 (n=53) | 1.17 (n=42) |
| 41–120 entries | 1.02 (n=10) | 1.31 (n=29) |

So mutual play looks like a fairly stable property of a jam's community, and
jams whose community lacks it are the ones that stop. That is a real finding,
and it is not the hypothesis as stated. "It died because it stopped being
played" is not supported; "it stopped because it was never much played,
relative to its peers" is.

Power caveat: n=97 dead series. p=0.057 on the trend means a small decline
cannot be ruled out, not that none exists.

### The individual-level mechanism does hold

65,073 author-edition rows. Return rate to the next edition, by ratings
received, holding constant how much the author rated others (`coolness` —
which drives ratings received through itch's karma-weighted queue, and is the
confound that would otherwise explain everything):

| | ratingQ1 | Q2 | Q3 | Q4 | Q5 | spread |
|---|---|---|---|---|---|---|
| coolQ1 | 11.5% | 13.0% | 17.7% | 18.1% | 20.4% | +8.9pt |
| coolQ2 | 14.0% | 15.1% | 18.5% | 21.0% | 22.1% | +8.1pt |
| coolQ3 | 17.3% | 19.2% | 21.9% | 22.5% | 26.8% | +9.5pt |
| coolQ4 | 21.0% | 20.0% | 23.7% | 24.2% | 29.9% | +9.9pt |

Being played is worth about +9pt on returning, in every engagement stratum,
and it survives controlling for the jam's own score. But **playing others is
worth more** (+12.5pt as a main effect). The mechanism that keeps people
coming back is reciprocal, and the receiving half is the smaller half.



### …but most of it is sorting, not response

The stratification above holds `coolness` fixed in bands. Author fixed
effects do better: every time-invariant thing about a person — commitment,
sociability, skill, free time — is differenced out, because each author is
compared only against themselves. Attention is measured as the entry's
percentile in its own jam's rating distribution, so the estimate is the
effect of going from the least- to the most-rated entry in a jam.

Full panel: 168,286 author-edition rows, 96,303 authors, 31,928 of them
appearing more than once and so contributing to the fixed effect.

| estimate | effect | 95% CI (author-clustered bootstrap) |
|---|---|---|
| pooled, between + within authors | **+12.9%** | — |
| within author (31,928 repeat authors, 103,911 rows) | **+5.2%** | **+3.8% to +6.4%** |
| …with the jam's own score controlled (n=87,145) | **+4.4%** | — |

**The mechanism is real.** Holding the person fixed, going from the least- to
the most-rated entry in a jam raises the chance of entering the next edition
by about 5 points, and 4 points once the jam's own score is controlled. The
interval is comfortably clear of zero.

About 60% of the pooled association is this within-person response; the other
40% is sorting — people who get attention are also disproportionately people
who come back anyway. So the naive number roughly doubles the truth, but the
truth is not zero.

(An earlier version of this table, computed on a panel dominated by three
large series, reported +2.1% with an interval spanning zero. That was a
sample artifact; the full panel is nearly four times larger and the estimate
is stable and significant.)

A caution on the method: residualising attention on score and refitting a
one-variable model inflates the slope mechanically, because it shrinks
var(x) without shrinking cov(x, y) proportionally. `within_author.py` fits
both regressors jointly instead. The two-regressor and one-regressor numbers
above sit on the same subsample so they are comparable.

### Why there is no regression discontinuity here

The plan was to exploit itch's minimum-ratings-to-be-ranked threshold. **That
threshold is not in force in the data.** Of the 395 jams with a clean
ranked/unranked split by rating count, 391 have their highest *unranked*
entry at exactly 0 ratings, and ranked entries start at 1. The only
discontinuity is between no ratings and any ratings, and getting zero ratings
is not close to random assignment. No RDD is available; author fixed effects
are the strongest identification this data supports.

## Status

Done: jam-level collection (15,424 jams), series/death classification,
scale-aware rating metrics, the platform baseline (689 jams stratified by
year × size), and the participant panel.

Collection is complete: 2,676 editions with metrics across 15,425 jams,
224,658 submissions, a 168,286-row author panel, 94 MB of cached responses.
All numbers above are from the full data.

The regression discontinuity is off the table -- the threshold it needed does
not exist in the data (see above). Author fixed effects are the strongest
design available here, and they cut the individual-level effect to roughly
40% of its naive size while leaving it clearly non-zero.

Known weaknesses, in order of how much they should worry you:

1. **Power.** 97 dead series with enough history. The trend result at p=0.057
   is "no detectable decline", not "no decline" -- and it is close enough to
   the line that more data could move it.
2. **Death is inferred**, from silence exceeding 2× a series' own median gap.
   No sensitivity analysis over `k` has been run.
3. **The sample frame leaks.** Paginated crawling of a reordering listing
   yielded 15,424 unique jams from 21,000 card slots, and it demonstrably
   missed at least one known jam (Ebitengine 2025, added by hand).
4. **`coolness` is a proxy**, documented by itch as rising when you rate
   others, not as an exact count. `given`, `closure` and `cohort_ratio` all
   inherit that.
