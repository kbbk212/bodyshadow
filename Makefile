# No make on Windows? Each recipe is a plain `uv run ...` command — run it directly.
.PHONY: demo demo-clean test bench features figures clips lint data audit reproduce reproduce-quick regression matches-needed
data:            ; uv run python -m scripts.fetch_data --config configs/paths.yaml && uv run python -m scripts.convert_match --config configs/paths.yaml
audit:           ; uv run python -m scripts.audit.run_all --config configs/paths.yaml
lint:            ; uv run ruff check . && uv run ruff format --check .
test:            ; uv run pytest -q -m "not bench and not slow"
bench:           ; uv run pytest -q -m bench
demo:            ; uv run python -m scripts.run_demo --config configs/paths.demo.yaml
demo-clean:      ; uv run python -m scripts.run_demo --config configs/paths.demo.yaml --clean
reproduce:       ; uv run python -m scripts.reproduce --config configs/paths.yaml
reproduce-quick: ; uv run python -m scripts.reproduce --config configs/paths.yaml --fetch --no-pose --only 7m
regression:      ; uv run python -m scripts.kit_regression --config configs/paths.yaml
matches-needed:  ; uv run python -m scripts.matches_needed --config configs/paths.demo.yaml
features:        ; uv run python -m scripts.build_surrogate_features --config configs/paths.yaml
figures:         ; uv run python -m scripts.make_figures --config configs/paths.yaml --only all
clips:           ; uv sync --extra render && uv run python -m scripts.render_clip --config configs/paths.yaml --kind linebreak && uv run python -m scripts.render_clip --config configs/paths.yaml --kind headscan
