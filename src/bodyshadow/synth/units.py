"""Synthetic player-by-match tables with a planted skill (phase 8a), in the kit's input format.

The league copies the real data's structure (`configs/synth.yaml` `units`, from `scripts.synth_calibrate`): 13
teams, the real number of matches per team, squads that rotate so a player appears in about two matches, the real
position mix and exposure per player-match. Each value is

    value = position effect + team-match effect + skill + noise / sqrt(weight)

with the per-moment noise SD set to 1, so `skill_sd` is in units of the noise of one median player-match.
`matches_per_player` replaces the schedule with a round robin in which every player plays that many matches. The
outcome carries `link` x the standardised skill; the placebo has every effect but the skill.
"""

import numpy as np
import polars as pl

from bodyshadow.config import Config


def _schedule(team_matches: list[int], rng: np.random.Generator) -> list[tuple[int, int]]:
    """Pairs of teams whose per-team counts match `team_matches` as closely as a greedy pairing allows."""
    left = {t: c for t, c in enumerate(team_matches)}
    pairs = []
    while sum(c > 0 for c in left.values()) >= 2:
        order = sorted(
            (t for t, c in left.items() if c > 0), key=lambda t: (-left[t], rng.random())
        )
        a = order[0]
        b = order[1 + int(rng.integers(0, len(order) - 1))] if len(order) > 2 else order[1]
        pairs.append((a, b))
        left[a] -= 1
        left[b] -= 1
    return pairs


def _round_robin(n_teams: int, matches_per_team: int) -> list[tuple[int, int]]:
    """Circle-method rounds (a bye when the count is odd) until every team has `matches_per_team` matches."""
    slots = list(range(n_teams)) + ([-1] if n_teams % 2 else [])
    played = np.zeros(n_teams, int)
    out = []
    while played.min() < matches_per_team:
        half = len(slots) // 2
        for a, b in zip(slots[:half], reversed(slots[half:]), strict=True):
            if a >= 0 and b >= 0 and played[a] < matches_per_team and played[b] < matches_per_team:
                out.append((a, b))
                played[a] += 1
                played[b] += 1
        slots = [slots[0], slots[-1], *slots[1:-1]]
    return out


def generate_units(
    cfg: Config,
    skill_sd: float,
    matches_per_player: int | None = None,
    link: float = 0.0,
    placebo: bool = False,
    seed: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """`(units, outcome)`: one row per player-match, and the outcome per player-match."""
    u = cfg.synth.units
    rng = np.random.default_rng(int(cfg.synth.seed) if seed is None else seed)
    n_teams = len(u["team_matches"])
    groups = list(u["position_shares"])
    shares = np.asarray([u["position_shares"][g] for g in groups], float)
    shares = shares / shares.sum()
    rich = matches_per_player is not None
    squad = int(u["starters"]) if rich else int(u["squad"])
    pos_effect = dict(
        zip(groups, rng.normal(0.0, float(u["position_sd"]), len(groups)), strict=True)
    )
    players = []
    for t in range(n_teams):
        pg = rng.choice(groups, size=squad, p=shares)
        regular = rng.uniform(0.3, 1.0, squad) if not rich else np.ones(squad)
        players.append([(t * 1000 + i, str(pg[i]), float(regular[i])) for i in range(squad)])
    skill = {p: rng.normal(0.0, skill_sd) for team in players for p, _, _ in team}
    pairs = (
        _round_robin(n_teams, int(matches_per_player))
        if rich
        else _schedule(list(u["team_matches"]), rng)
    )
    w_med, w_sd = float(u["weight_median"]), float(u["weight_log_sd"])
    noise_scale = np.sqrt(
        w_med
    )  # skill and effects are in units of one median player-match's noise
    rows = []
    for m, (ta, tb) in enumerate(pairs):
        for t in (ta, tb):
            team_eff = rng.normal(0.0, float(u["team_match_sd"]))
            squad_t = players[t]
            if rich:
                chosen = squad_t
            else:
                k = min(int(u["starters"]), len(squad_t))
                p = np.asarray([s[2] for s in squad_t])
                idx = rng.choice(len(squad_t), size=k, replace=False, p=p / p.sum())
                chosen = [squad_t[i] for i in idx]
            for pid, group, _ in chosen:
                w = float(np.exp(rng.normal(np.log(w_med), w_sd)))
                base = pos_effect[group] + team_eff
                noise = rng.normal(0.0, 1.0) * np.sqrt(w_med / w)
                row = {"match_id": m, "player_id": pid, "team_id": t, "position_group": group, "match_order": m, "value": (base + skill[pid] + noise) / noise_scale, "weight": w}  # fmt: skip
                if placebo:
                    row["placebo"] = (
                        base + rng.normal(0.0, 1.0) * np.sqrt(w_med / w)
                    ) / noise_scale
                rows.append(row)
    units = pl.DataFrame(rows)
    sd = float(np.std(list(skill.values()))) or 1.0
    z = units["player_id"].replace_strict(skill, return_dtype=pl.Float64).to_numpy() / sd
    outcome = units.select("match_id", "player_id").with_columns(pl.Series("outcome", link * z + rng.normal(0.0, 1.0, units.height)))  # fmt: skip
    return units, outcome
