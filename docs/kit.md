# The metric kit: does your defender metric survive?

The kit takes **one value per player per match** for any defender metric and asks the questions that decide
whether it measures the player. It is the test every study in this project went through, packaged so you can run
it on your own metric.

## Quick start

```bash
uv sync
make demo                      # the kit on synthetic data, about a minute; no real data needed
uv run python -m scripts.check_metric --config configs/paths.yaml \
    --units my_metric.parquet --outcome my_outcome.parquet --name "my metric" --out outputs/kit/my_metric
```

In Python:

```python
from bodyshadow.config import load_config
from bodyshadow.kit import check

report = check(units, load_config("configs/paths.yaml"), outcome=outcome, placebo=["placebo_value"])
print(report.verdict, report.sentence)
open("report.md", "w").write(report.to_markdown())
report.figure(Path("figure.png"))
```

## Input

**Units** (Parquet or CSV), one row per player per match:

| Column | Meaning |
|---|---|
| `match_id`, `player_id`, `team_id` | identifiers; a player belongs to one team in a match |
| `position_group` | e.g. Central Defender, Full Back; used to remove position |
| `match_order` | a number that orders matches in time (kick-off rank) |
| `value` | your metric for that player in that match |
| `weight` | the exposure behind `value` (moments, opportunities, minutes); must be positive |
| `team_mean` | optional: the team's value in that match; otherwise the weighted mean of its players in the table |
| any placebo column | optional: the same metric computed where the player cannot matter |

**Outcome** (optional): `match_id, player_id, outcome`, oriented so that a **good** metric goes with a **higher**
outcome (for example interceptions per 100 opportunities, or minus progress conceded).

## The checks

| Check | Question | How |
|---|---|---|
| C0 exposure | Can this table show anything? | Players with two or more matches with at least `kit.min_half_weight` exposure in each half; median matches per player; a warning when values pile up at a minimum or maximum |
| C1 stability | Does a player's value hold from one match to the next? | Odd vs even matches in time, weighted means, Pearson r stepped up to full length (`r_full`), players resampled 2,000 times. Passes when the one-sided 5th percentile is above 0. Three variants: (a) raw, (b) position removed, (c) position and the team's match removed. (b) decides |
| C2 power | If players truly differed, would C1 have seen it? | A player effect of 0.25, 0.5 and 1 SD is added; the share of passes. Below 0.5 at 0.5 SD, a failure is called underpowered |
| C3 placebo | Is it the player, or the situation? | C1 (b) on each placebo column. A placebo as stable as the metric means it follows the situation or role |
| C4 outcome | Does it go with results in matches it was not measured on? | The player's value from their other matches against the outcome in the held-out match, both centred on position; r with a player bootstrap and the smallest r the sample could detect |

## The verdict (first matching row)

| Verdict | Meaning |
|---|---|
| `insufficient_data` | fewer than `kit.min_players` players can be tested |
| `not_shown_underpowered` | C1 fails and C2 says it could not have seen a real difference |
| `not_stable` | C1 fails with enough power |
| `follows_situation` | C1 passes, but a placebo is at least as stable |
| `team_not_player` | stable beyond position, not beyond the team's match |
| `stable_no_link` | a stable player habit, no shown link to the outcome (or no outcome given) |
| `performance_candidate` | stable, beyond position and team, ahead of the placebo, linked to the outcome in other matches |

`performance_candidate` is a candidate, not a proof: confirm it on matches the kit has not seen.

## Where it comes from

C1 is exactly the across-match test of Phases 7e–7m. `scripts/kit_regression.py` feeds those studies' saved tables to
the kit and reproduces their registered results (7f, 7g, 7i and the 7m team table to four decimals; 7e's point
estimate). `docs/studies.yaml` lists all 16 studies and where each one stopped. `docs/pitfalls.md` lists the traps
that fooled or nearly fooled these tests.

## How much data is enough?

`uv run python -m scripts.matches_needed --config configs/paths.demo.yaml` plants a known skill in synthetic leagues
shaped like this dataset and records how often C1 finds it. With the open data's median of two matches per player, a
small skill (0.25 of one match's noise) is found about 12 % of the time; with 10 matches, about 75 %; with 20,
nearly always.
