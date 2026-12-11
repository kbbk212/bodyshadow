"""Config loading: one entry YAML naming the data roots, plus one YAML per section in `config_dir`.

Loaded once in each typer command and passed down; no function body reads YAML. Sections listed in
`SECTION_KEYS` are strict at the top level (unknown or missing keys raise). Sections not yet
registered load as whatever they contain, so a phase can add its file before its keys are
registered here.

Relative paths in the entry file resolve against the project root, i.e. the parent of `config_dir`.
The entry file may carry an `overrides:` mapping of dotted keys (`value.sensitivity.lhs_draws: 5`)
applied after the section files are read; an override naming a key that does not exist raises.
"""

import copy
import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

ENTRY_KEYS = frozenset(
    {
        "config_dir",
        "raw_root",
        "parquet_root",
        "derived_root",
        "outputs_root",
        "synthetic_root",
        "use_synthetic",
    }
)
ENTRY_OPTIONAL_KEYS = frozenset({"overrides"})
PATH_KEYS = ("raw_root", "parquet_root", "derived_root", "outputs_root", "synthetic_root")

SECTION_KEYS: dict[str, frozenset[str]] = {
    "data": frozenset(
        {
            "repo_tree_api",
            "repo_data_prefix",
            "repo_raw_base",
            "repo_lfs_base",
            "pose_manifest",
            "pose_dir",
            "pose_match_ids",
            "tracking_fps",
            "pose_fps",
            "event_y_mirror",
            "geometry_source",
            "player_id_field",
        }
    ),
    "pitch": frozenset(
        {"length_m", "width_m", "goal_width_m", "goal_height_m", "origin", "attack_direction"}
    ),
    "runtime": frozenset(
        {"min_free_ram_gb", "peak_rss_budget_gb", "log_dir", "convert_batch_frames"}
    ),
    "stream": frozenset(
        {
            "subsample_hz",
            "defender_radius_m",
            "drop_keypoints",
            "min_sequence_frames",
            "possession_gap_frames",
            "fallback_enabled",
            "fallback_control_radius_m",
            "fallback_min_frames",
        }
    ),
    "pose": frozenset(
        {
            "max_joint_err_cm",
            "core_joints",
            "ground_anchor",
            "ground_window_s",
            "ground_joint_height_m",
            "savgol_window_frames",
            "savgol_polyorder",
            "bone_length_max_dev_pct",
            "max_gap_frames",
            "swap_cost_margin",
            "swap_min_joints",
            "ground_max_abs_offset_m",
            "usable_segments",
            "height_upright_max_speed_mps",
            "height_upright_max_tilt_deg",
            "head_top_above_ear_m",
            "height_valid_range_m",
        }
    ),
    "anthropometry": frozenset(
        {
            "segments",
            "radius_multiplier",
            "torso_mode",
            "scale_radii_by_height",
            "reference_height_m",
            "radius_scale_clip",
            "canonical_stance",
        }
    ),
    "geometry": frozenset(
        {
            "goal_grid",
            "ray_chunk",
            "ball_height_fallback_m",
            "ball_z_mode",
            "weighting",
            "exclude_ball_inside_body",
            "benchmark_min_defender_frames_per_s",
            "aim_prior",
        }
    ),
    "passblock": frozenset(
        {
            "min_pass_length_m",
            "max_pass_length_m",
            "drop_outcomes",
            "drop_restarts",
            "drop_fully_extrapolated",
            "sync_window_frames",
            "release_refine_pose_frames",
            "lofted_z_m",
            "defenders_per_pass",
            "fixed_shadow_width_m",
            "fixed_width_grid",
            "ground_band_m",
            "lofted_band_m",
            "reaction_s",
            "reach_m",
            "v_max_mps",
            "estimator",
            "logistic_C",
            "spline_knots",
            "xgb_robustness",
            "cv",
            "bootstrap_cluster",
            "bootstrap_reps",
            "use_skillcorner_xpass",
            "mde_sim_reps",
            "mde_betas",
            "mde_bootstrap_reps",
            "mde_power",
            "min_passes_for_ranking",
            "seed",
        }
    ),
    "value": frozenset(
        {
            "v_form",
            "v_params",
            "max_shot_distance_m",
            "keeper",
            "per90_minutes_basis",
            "min_rank_exposure_s",
            "joint_jitter",
            "jitter_draw",
            "seed",
            "close_range_dv",
            "sensitivity",
        }
    ),
    "surrogate": frozenset(
        {
            "train_hz",
            "density_radius_m",
            "heading_min_speed_mps",
            "heading_hold_s",
            "penalty_area_depth_m",
            "penalty_area_width_m",
            "deriv_window_s",
            "set_piece_window_s",
            "transition_window_s",
            "targets",
            "hurdle",
            "n_threads",
            "player_kfold_splits",
            "shap_sample",
            "limits_rel_mae_threshold",
            "seed",
            "bootstrap_reps",
            "xgb",
        }
    ),
    "validation": frozenset(
        {
            "within_match_split",
            "min_exposure_per_half_s",
            "min_passes_per_half",
            "min_matches_per_player",
            "min_minutes_per_half",
            "min_exposure_per_match_s",
            "bootstrap_reps",
            "random_halvings",
            "icc_bootstrap_reps",
            "position_source",
            "conceded_measures",
            "top_n",
            "top_n_pose",
        }
    ),
    "shadow": frozenset(
        {
            "instant",
            "ball_radius_m",
            "dot_width_m",
            "dot_width_arm_m",
            "near_lane_m",
            "require_detected",
            "min_possessions_per_match",
            "choice_covariates",
            "choice_bootstrap_reps",
            "ratio_bootstrap_reps",
            "distance_bands_m",
            "xthreat_bin_m",
            "seed",
        }
    ),
    "engage": frozenset(
        {
            "subtypes",
            "subtype_arm",
            "facing_max_lag_s",
            "horizon_s",
            "horizon_arms_s",
            "ball_gap_s",
            "progress_threshold_m",
            "lost_window_s",
            "min_units",
            "placebo_min_dist_m",
            "spline_df_x",
            "spline_df_y",
            "bootstrap_reps",
            "lomo_sign_share",
            "mde_effects",
            "mde_reps",
            "mde_bootstrap_reps",
            "mde_gate_effect",
            "mde_gate_power",
            "threat_corr_flag",
            "calibration_ball_dist_m",
            "pcoe",
            "press",
            "intercept",
            "seed",
        }
    ),
    "posture": frozenset(
        {
            "close_m",
            "gap_s",
            "still_speed_mps",
            "gate_snr",
            "placebo_min_dist_m",
            "before_window_s",
            "shot_window_s",
            "min_half_moments",
            "settle_offset_s",
            "close_arms_m",
            "quintile_min_steps",
            "bridge_min_r2",
            "bootstrap_reps",
            "halvings",
            "holm_alpha",
            "power",
            "transfer",
            "seed",
        }
    ),
    "behaviour": frozenset(
        {
            "arrival_m",
            "arrival_lag_s",
            "cover_m",
            "cover_arms_m",
            "double_team_m",
            "double_team_arms_m",
            "run_window_s",
            "run_window_arms_s",
            "reaction_mps",
            "reaction_hold_s",
            "before_window_s",
            "shot_window_s",
            "placebo_min_dist_m",
            "halves_seed",
            "bootstrap_reps",
            "arm_bootstrap_reps",
            "holm_alpha",
            "quintile_min_steps",
            "power",
            "min_supported_for_score",
            "seed",
        }
    ),
    "space": frozenset(
        {
            "hz",
            "arm_hz",
            "grid_m",
            "tau_s",
            "ball_reach_m",
            "reaction_s",
            "v_max_mps",
            "reach_m",
            "turn_cost_s",
            "min_frames",
            "min_frames_arm",
            "min_detected_arm",
            "danger",
            "ghost",
            "arms",
            "bootstrap_reps",
            "arm_bootstrap_reps",
            "lomo_sign_share",
            "negative_bins",
            "power",
            "seed",
        }
    ),
    "reaction": frozenset(
        {
            "max_dist_m",
            "window_s",
            "dv_mps",
            "dv_arms_mps",
            "hold_s",
            "hold_3d_s",
            "yaw_rate_dps",
            "acc_mps2",
            "min_moments",
            "near_arm_m",
            "ball_arm_s",
            "g0_min_rho",
            "g0_min_lo",
            "bootstrap_reps",
            "power",
            "seed",
        }
    ),
    "scanning": frozenset(
        {
            "max_dist_ball_m",
            "window_s",
            "min_pose_share",
            "still_speed_mps",
            "jitter_max_deg",
            "agreement_max_deg",
            "scan_min_swing_deg",
            "scan_max_return_s",
            "swing_arms_deg",
            "off_ball_deg",
            "min_units_half",
            "bootstrap_reps",
            "power",
            "t2_odds_ratio",
            "t2_power_gate",
            "seed",
            "posthoc",
            "profile",
        }
    ),
    "backline": frozenset(
        {
            "line_groups",
            "midfield_group",
            "min_line",
            "max_line",
            "behind_margin_m",
            "behind_margin_arms_m",
            "hold_frames",
            "clear_s",
            "recent_break_s",
            "break_window_s",
            "break_window_arms_s",
            "shot_window_s",
            "min_detected_arm",
            "min_team_moments",
            "min_exposure",
            "spline_df_depth",
            "spline_df_y",
            "bootstrap_reps",
            "power",
            "seed",
        }
    ),
    "kit": frozenset(
        {
            "min_half_weight",
            "min_players",
            "bound_warn",
            "bootstrap_reps",
            "one_sided_q",
            "power",
            "seed",
        }
    ),
    "synth": frozenset(
        {
            "seed",
            "n_matches",
            "minutes_per_match",
            "tracking_fps",
            "pose_fps",
            "pose_coverage",
            "joint_err_cm",
            "z_datum_jitter_m",
            "max_speed_mps",
            "max_accel_mps2",
            "pass_rate_per_min",
            "lofted_share",
            "shot_rate_per_min",
            "beta",
            "planted_body_effect",
            "posture_rates",
            "noise",
            "units",
        }
    ),
    "figures": frozenset(
        {"studies", "curve", "out_dir", "median_matches", "width_px", "dpi", "clip"}
    ),
}


class ConfigError(ValueError):
    """A config file is missing, malformed, or has unknown/missing keys."""


class Section(Mapping):
    """Read-only mapping with attribute access; nested mappings are Sections too."""

    def __init__(self, name: str, values: Mapping[str, Any]):
        frozen = {k: _freeze(f"{name}.{k}", v) for k, v in values.items()}
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_values", MappingProxyType(frozen))

    def __getattr__(self, key: str) -> Any:
        try:
            return self._values[key]
        except KeyError:
            raise AttributeError(f"config section '{self._name}' has no key '{key}'") from None

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError("config is read-only")

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"Section({self._name!r}, {dict(self._values)!r})"

    def to_dict(self) -> dict[str, Any]:
        return {k: _thaw(v) for k, v in self._values.items()}


def _freeze(name: str, value: Any) -> Any:
    if isinstance(value, Mapping):
        return Section(name, value)
    if isinstance(value, list):
        return tuple(_freeze(name, v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Section):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    if isinstance(value, Path):
        return value.as_posix()
    return value


class Config:
    """The resolved configuration: `cfg.paths` (entry file) plus one attribute per section file."""

    def __init__(self, entry: Path, root: Path, paths: Section, sections: dict[str, Section]):
        self.entry = entry
        self.root = root
        self.paths = paths
        self._sections = sections

    def __getattr__(self, name: str) -> Section:
        sections = self.__dict__.get("_sections", {})
        if name in sections:
            return sections[name]
        raise AttributeError(f"no config section '{name}' (files: {sorted(sections)})")

    @property
    def sections(self) -> tuple[str, ...]:
        return tuple(sorted(self._sections))

    def to_dict(self) -> dict[str, Any]:
        out = {"paths": self.paths.to_dict()}
        out.update({k: v.to_dict() for k, v in sorted(self._sections.items())})
        return out

    def hash(self, sections: Iterable[str] | None = None) -> str:
        """Stable sha1 of the resolved config (after overrides).

        Paths are excluded, so moving the data never invalidates a stage. Pass `sections` to hash
        only the sections a stage depends on, so tuning `figures` does not invalidate `pose_clean`.
        """
        names = sorted(self._sections) if sections is None else sorted(set(sections))
        unknown = set(names) - set(self._sections)
        if unknown:
            raise ConfigError(f"cannot hash unknown sections {sorted(unknown)}")
        payload = {k: self._sections[k].to_dict() for k in names}
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha1(blob).hexdigest()


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping, got {type(data).__name__}")
    return data


def _check_keys(where: str, got: set[str], required: frozenset[str], optional=frozenset()) -> None:
    unknown = got - required - optional
    missing = required - got
    if unknown or missing:
        parts = []
        if unknown:
            parts.append(f"unknown keys {sorted(unknown)}")
        if missing:
            parts.append(f"missing keys {sorted(missing)}")
        raise ConfigError(f"{where}: " + "; ".join(parts))


def apply_overrides(cfg_dict: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of `cfg_dict` (section name -> values) with dotted-key overrides applied.

    Every override must name an existing key: an override cannot introduce new keys, so a typo in
    `paths.demo.yaml` fails loudly instead of silently running with the default.
    """
    out = copy.deepcopy(cfg_dict)
    for dotted, value in overrides.items():
        parts = str(dotted).split(".")
        if len(parts) < 2 or not all(parts):
            raise ConfigError(f"override '{dotted}': expected 'section.key[.subkey...]'")
        node = out
        for i, part in enumerate(parts):
            if not isinstance(node, dict) or part not in node:
                where = ".".join(parts[:i]) or "<sections>"
                raise ConfigError(f"override '{dotted}': no key '{part}' in {where}")
            if i == len(parts) - 1:
                node[part] = copy.deepcopy(value)
            else:
                node = node[part]
    return out


def load_config(entry: Path | str) -> Config:
    """Load the entry file and every section YAML in its `config_dir` (entry files excluded)."""
    entry = Path(entry).resolve()
    if not entry.is_file():
        raise ConfigError(f"entry config not found: {entry}")
    raw = _read_yaml(entry)
    _check_keys(str(entry), set(raw), ENTRY_KEYS, ENTRY_OPTIONAL_KEYS)

    config_dir = Path(raw["config_dir"])
    if not config_dir.is_absolute():
        config_dir = (entry.parent.parent / config_dir).resolve()
    if not config_dir.is_dir():
        raise ConfigError(f"config_dir not found: {config_dir}")
    root = config_dir.parent

    paths = dict(raw)
    for key in PATH_KEYS:
        p = Path(paths[key])
        paths[key] = p if p.is_absolute() else (root / p)
    paths["config_dir"] = config_dir

    values: dict[str, dict[str, Any]] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        name = path.stem
        if name == "paths" or name.startswith("paths."):
            continue
        values[name] = _read_yaml(path)
        if name in SECTION_KEYS:
            _check_keys(str(path), set(values[name]), SECTION_KEYS[name])

    missing_files = set(SECTION_KEYS) - set(values)
    if missing_files:
        raise ConfigError(f"{config_dir}: missing section files {sorted(missing_files)}")

    overrides = raw.get("overrides") or {}
    if not isinstance(overrides, Mapping):
        raise ConfigError(f"{entry}: 'overrides' must be a mapping of dotted keys")
    values = apply_overrides(values, overrides)

    sections = {name: Section(name, v) for name, v in values.items()}
    return Config(entry, root, Section("paths", paths), sections)
