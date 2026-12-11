# bodyshadow

<!-- TODO: CI badge — add once a GitHub remote exists:
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml) -->

<!-- DRAFT written by Claude at the entrant's request (4 Dec). Cup rule: the README must be in the entrant's own
words; rewrite before submitting. Numbers: docs/readme_facts.md. Check limits:
uv run python scripts/check_readme_words.py README.md -->

**Before you trust a defender metric, test it.** I ran 16 defender measures through the same checks on SkillCorner's
open data, and none survived. This repository is the kit that runs those checks on yours, and tells you how many
matches you need first.

<!-- Video: [3-minute video](https://www.youtube.com/watch?v=...) -->

## What I did

I set out to measure defending: how a defender's body, positioning and decisions change what the attack can do.
Using 20 A-League 2024/25 matches, with 3D body pose for two of them, I ran 16 studies, from body width in passing
lanes to head scanning before a pass and breaks of the back line. Every study went through the same checks, and
those checks became the main product: a small open-source kit that tells you whether a player metric deserves trust.

## Why this problem

Defending is the part of football that data describes worst. Good defending often leaves no event behind: the pass
that was never played. So defensive metrics are built from positions and models, and they rarely face the basic
question: does a player's value hold from one match to the next? If not, a ranking built on it is noise. Open data
makes this harder: here a player appears in a median of two matches.

## How

The data is 2D tracking for all matches and 3D pose for two; after cleaning, 81.9 % of defender-frames near the ball
have a usable body. Each metric had to answer four questions:

1. **Stable:** does a player's value hold between their odd and even matches?
2. **Beyond position and team:** is it still stable once position and team are removed?
3. **Beats a placebo:** is it the player, or the situation, such as a nearby defender who was not involved?
4. **Linked to an outcome:** does it go with results in matches it was not measured on?

Thirteen of the sixteen studies were pre-registered: the plan was committed on its own before the first run on real
data, so the tests could not bend to the results. The kit packages these checks. It takes one row per player per match,
returns a verdict, a report and a figure in seconds, and reproduces the studies' own results. To show what the
checks can see, it also builds synthetic leagues shaped like this data, plants a skill of known size, and counts how
often it is found.

## Results

![Figure 1: the 16 studies against the kit's checks](docs/figures/fig1_survival.png)

*Figure 1. The 16 studies against the checks. Filled: passes; half: partly; cross: fails; ring: too little data to
tell; dash: not tested.*

No defender metric passed every check. Most were stable only because of where the player plays, did no better than a
placebo, or had too little data to tell. The last reason matters most: with two matches per player, a small but real
skill is found only about 12 % of the time; with ten matches, about 75 %. The conclusion is not that defending cannot
be measured, but that it cannot be measured on this much data.

![Figure 2: chance the kit finds a real skill, by matches per player](docs/figures/fig2_matches_needed.png)

*Figure 2. How often the kit finds a planted skill, by matches per player.*

Two results held up in part. **Line breaks:** as a check that the measure makes sense, moments just before the ball
gets past the last defender are followed by a shot within 10 seconds 36.5 % of the time, against 7.3 % otherwise.
Whether some teams or defenders consistently allow fewer breaks could not be shown: only 12 teams, and about three
breaks per defender per match. **Head scanning:** how often a defender looks away from the ball before a pass is a
stable habit within a match (+0.78), and stays stable once pose noise is removed (+0.76; both checks added after the
registered test). It needs 3D pose, no player appears in both 3D matches, and it shows no link to interceptions. It still shows who
scans more: centre-backs range from 0.17 to 0.62 scans per moment ([per-player profile](docs/phase7h_scan_profile.md)).

## What it means

Test a metric before you trust it, and find out how many matches you need before collecting them. Given a season,
the open questions here become testable: whether teams differ in how often their line breaks, whether interceptions
over expected are a skill, and, with pose across matches, whether scanning is a lasting trait. Because the checks
are fixed, reports from different leagues are comparable, and a failure comes with its power, so a negative result
still says something. Bring your own metric as one row per player per match:

```bash
uv run python -m scripts.check_metric --config configs/paths.yaml \
    --units my_metric.parquet --outcome my_outcome.parquet --name "my metric" --out outputs/kit/my_metric
```

Guide: [docs/kit.md](docs/kit.md); common mistakes: [docs/pitfalls.md](docs/pitfalls.md).

## Reproduce

The demo needs no real data and takes about 35 seconds; the studies need the SkillCorner data (3.2 GB).

```bash
uv sync                  # Python 3.11 environment from uv.lock
make demo                # the kit on synthetic data
make data                # download and convert the SkillCorner open data
make reproduce-quick     # one study (the back line) end to end
make reproduce           # every study
make figures             # the two figures, from committed files
make clips               # the video clips (real data; installs the render extra)
```

Without `make` (Windows):

```bash
uv run python -m scripts.run_demo --config configs/paths.demo.yaml
uv run python -m scripts.fetch_data --config configs/paths.yaml
uv run python -m scripts.convert_match --config configs/paths.yaml
uv run python -m scripts.reproduce --config configs/paths.yaml --fetch --no-pose --only 7m
uv run python -m scripts.reproduce --config configs/paths.yaml
uv run python -m scripts.make_figures --config configs/paths.yaml --only all
```

Details: [docs/reproducibility.md](docs/reproducibility.md); every number and its source:
[docs/readme_facts.md](docs/readme_facts.md).

## Data and credits

- **Data:** [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT): tracking, events, phases of play
  and metadata for 20 matches, plus body-pose files for two, hosted on Hugging Face. No data is committed here;
  `make data` downloads it.
- **Synthetic data:** the demo runs on data generated by this repository, not external data.
- **Libraries:** open-source Python libraries, each listed with its licence in [NOTICE.md](NOTICE.md).

MIT licensed: see [LICENSE.md](LICENSE.md).
