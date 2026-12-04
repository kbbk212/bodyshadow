# Reproducing the results

Everything runs from a fresh clone with [uv](https://docs.astral.sh/uv/) and Python 3.11. `make` is optional: every
target is a plain `uv run ...` command (see the `Makefile`).

## 1. The demo (no SkillCorner data)

```bash
uv sync --frozen
make demo          # or: uv run python -m scripts.run_demo --config configs/paths.demo.yaml
```

About 35 s on the development laptop. It runs the metric kit on three synthetic leagues, draws the matches-needed
curve and tabulates the 16 real studies from `docs/studies.yaml`. Output: `outputs/demo/README.md` and its folders.
All its numbers are synthetic except that table.

## 2. One study from the real data (the quick path)

```bash
make reproduce-quick   # or: uv run python -m scripts.reproduce --config configs/paths.yaml --fetch --no-pose --only 7m
```

Downloads the tracking, events and phases for the 20 matches (about 2 GB from SkillCorner's open-data repository; no
body pose), converts them, and rebuilds Phase 7m (the back line). Once the data is on disk the four stages take about
3 minutes (measured 13 Nov 2026). The result is `docs/phase7m_results.md`.

## 3. Everything

```bash
make data          # all 20 matches, tracking + events + phases + the two body-pose files (3.2 GB raw)
make reproduce     # every study, in dependency order; `--only STUDY` for one study and what it needs
make regression    # the kit against the registered results of 7e, 7f, 7g, 7i and 7m
```

`uv run python -m scripts.reproduce --config configs/paths.yaml --list` prints the 49 stages. Stages that write tables
checkpoint each match, so a killed run resumes where it stopped; the time per stage goes to `outputs/reproduce.json`.

**Run time.** The full chain has not yet been timed end to end on a clean machine. Stage times recorded during the
project on the development laptop (8 GB RAM, Windows): pose conversion about 3 min per pose match; Phase 6a features
about 9 min; Phase 5 sensitivity about 40 min; Phase 7 validation, 7b, 7c and 7g evaluations about 6 to 8 min each;
most other stages 1 to 3 min. Expect a few hours in total.

**Memory.** Every stage streams by match and checks free memory before each one; the laptop ran everything with about
0.5 to 1.5 GB free.

## Environments tested

| Date | Where | What | Result |
|---|---|---|---|
| 13 Nov 2026 | development laptop, Windows 10 | `make demo` | 35 s |
| 13 Nov 2026 | development laptop | `reproduce --only 7m` (data present) | 3.1 min, same verdicts |
| 13 Nov 2026 | development laptop | `kit_regression` | all five studies match, worst difference 0.0000 |
| 13 Nov 2026 | fresh copy of the repository's files (6.7 MB, no data), new environment | `uv sync --frozen` 19 s (warm uv cache), demo 55 s | same results |
