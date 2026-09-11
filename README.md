# bodyshadow

<!-- TODO: CI badge — add once a GitHub remote exists:
[![CI](https://github.com/<owner>/<repo>/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/<owner>/<repo>/actions/workflows/ci.yml) -->

> Every spatial model in football treats a defender as a dot; using 3D pose we measure the body
> they actually occupy, show it changes pass-completion and shot-blocking probability materially,
> and provide a model that recovers it from ordinary 2D tracking so anyone can use it.

**TODO: written last (Phase 9).**

## Quick start

```bash
uv sync
make demo    # no make (Windows)? uv run python -m scripts.run_demo --config configs/paths.demo.yaml
```

MIT licensed — see `LICENSE.md`; third-party licences in `NOTICE.md`.
