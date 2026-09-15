# No make on Windows? Each recipe is a plain `uv run ...` command — run it directly.
.PHONY: demo demo-clean test bench features figures lint data audit
data:       ; uv run python -m scripts.fetch_data --config configs/paths.yaml && uv run python -m scripts.convert_match --config configs/paths.yaml
audit:      ; uv run python -m scripts.audit.run_all --config configs/paths.yaml
lint:       ; uv run ruff check . && uv run ruff format --check .
test:       ; uv run pytest -q -m "not bench and not slow"
bench:      ; @echo "TODO(phase 3c): uv run pytest -q -m bench"
demo:       ; uv run python -m scripts.run_demo --config configs/paths.demo.yaml
demo-clean: ; uv run python -m scripts.run_demo --config configs/paths.demo.yaml --clean
features:   ; @echo "TODO(phase 6a): uv run python -m scripts.build_surrogate_features --config configs/paths.yaml"
figures:    ; @echo "TODO(phase 9): uv run python -m scripts.make_figures --config configs/paths.yaml --only all"
