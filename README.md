# bodyshadow

<!-- TODO: CI badge — add once a GitHub remote exists:
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml) -->

*PySport × SkillCorner Analytics Cup 2.0 · theme: Defensive Positioning*

**A kit that tells you whether a defender metric can be trusted, and how many matches you need before it can.**
I built it by running 16 defender metrics through the same checks on SkillCorner's open data. It works on any metric
recorded per player (or team) per match; defending is where it is needed most, because good defending leaves few
events behind.

<!-- Video: [3-minute video](https://www.youtube.com/watch?v=...) -->

## The problem, in one scenario

Imagine a club looking for a centre-back. A "defensive positioning score" ranks Player X in the league's top five,
on three matches of data. Before paying for him, the club should ask three questions:

1. **Does the score hold for the same player from match to match?** With two matches per player, the median in open
   data, a small but real skill is found only about 12 % of the time. A top-five place may be luck.
2. **Is it the player, or the team around him?** In this data, when the engaging defender faces the ball carrier
   squarely, the carrier gains less ground: 53 cm per +0.1 in facing, over 12,870 engagements. It looks like a skill,
   until a teammate at least 8 m away, not involved, "predicts" it too, about half as strongly. Much of the effect is
   the whole side turning to the ball.
3. **How many matches would settle it?** About ten per player, to find that small skill three times in four.

Few defender metrics are put through these questions. This kit asks them for you.

## What the kit does

Give it one row per player per match. It runs four checks and returns a verdict, a report and a figure in seconds:

1. **Stable:** does a player's value hold between their odd and even matches?
2. **Beyond position and team:** is it still stable once position and team are removed?
3. **Beats a placebo:** is it the player, or the situation, such as a nearby defender who was not involved?
4. **Linked to an outcome:** does it go with results in matches it was not measured on?

It also builds synthetic leagues shaped like your data, plants a skill of known size, and counts how often it is
found: that is how many matches you need (Figure 2). The stability idea builds on the meta-analytics of
[Franks et al. (2016)](https://arxiv.org/abs/1609.09830); the placebo, power and held-out outcome checks are added here.

```bash
uv run python -m scripts.check_metric --config configs/paths.yaml \
    --units my_metric.parquet --outcome my_outcome.parquet --name "my metric" --out outputs/kit/my_metric
```

Guide: [docs/kit.md](docs/kit.md); common mistakes: [docs/pitfalls.md](docs/pitfalls.md).

![Figure 2: chance the kit finds a real skill, by matches per player](docs/figures/fig2_matches_needed.png)

*Figure 2. How often the kit finds a planted skill, by matches per player.*

## The worked example: 16 defender metrics

Using 20 A-League 2024/25 matches, I tested 16 ideas covering team shape, pressure, marking and defensive decisions,
from body width in passing lanes to head scanning before a pass. SkillCorner's 2D tracking shows where defenders
stand off the ball, the 3D body pose (two matches) how they stand and look, and the event data what followed. Thirteen were pre-registered: the plan was committed before the first
run on real data, so the tests could not bend to the results. The kit reproduces the studies' own results.

![Figure 1: the 16 studies against the kit's checks](docs/figures/fig1_survival.png)

*Figure 1. The 16 studies against the checks. Filled: passes; half: partly; cross: fails; ring: too little data to
tell; dash: not tested.*

None passed every check: most were stable only because of where the player plays, did no better than a placebo, or
had too little data to tell. Not "defending cannot be measured", but "not on this much data". Two signals held up in
part:

- **Line breaks.** Moments just before the ball gets past the last defender are followed by a shot within 10 seconds
  36.5 % of the time, against 7.3 % otherwise. Whether some teams concede fewer breaks needs more than 12 teams.
- **Head scanning.** How often a defender looks away from the ball before a pass, measured from 3D pose, is a stable
  habit within a match (+0.78) and differs a lot between players: centre-backs range from 0.17 to 0.62 scans per
  moment ([per-player profile](docs/phase7h_scan_profile.md)). It says who scans more, not who defends better, and
  showed no link to interceptions.

With a season of data, the next questions become testable: do some teams consistently concede fewer line breaks,
and is scanning a lasting trait?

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
