# bodyshadow

<!-- TODO: CI badge — add once a GitHub remote exists:
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml) -->

> Every spatial model in football treats a defender as a dot; using 3D pose we measure the body
> they actually occupy — about 35 cm more of a passing lane than the standard assumption, 48 cm
> when they are close — show how much of the goal that body takes away from a shooter, and provide
> a model that recovers it from ordinary 2D tracking so anyone can measure it on their own matches.

**Alternate headline (proposed after Phase 7, under review):**

> Every spatial model in football treats a defender as a dot; using 3D pose we measure the body
> they actually occupy — about 35 cm more of a passing lane than the standard assumption — and how
> much of the goal it takes away from a shooter. From ordinary 2D tracking we estimate two body
> habits, width and facing, that stay stable for the same defender across matches, also within his
> position; and we show what tracking cannot recover — the posture that decides close-range blocks
> — and how much pose a per-defender ranking would need.

**TODO: written last (Phase 9).**

## Quick start

```bash
uv sync
make demo    # no make (Windows)? uv run python -m scripts.run_demo --config configs/paths.demo.yaml
```

## Data and credits

- **Data:** [SkillCorner open data](https://github.com/SkillCorner/opendata) (MIT) — tracking,
  dynamic events, phases of play and match metadata for 20 matches, plus the body-pose files for two
  of them, hosted on Hugging Face and linked from that repository. No data is committed here;
  `scripts/fetch_data.py` downloads it.
- **Synthetic data:** `make demo` runs on data *generated* by this repository's own synthetic
  generator, so it works without the SkillCorner files. It is not external data.
- **Libraries:** built with open-source Python libraries (polars, pandera, NumPy, PyArrow, typer and
  others). Every dependency and its licence is listed in [NOTICE.md](NOTICE.md).

MIT licensed — see [LICENSE.md](LICENSE.md).
