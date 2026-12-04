"""The kit's verdict ladder (phase 8 §5.C): the first matching row wins."""

VERDICTS: dict[str, str] = {
    "insufficient_data": "Too few players appear in two or more qualifying matches to test anything.",
    "not_shown_underpowered": "Not shown to belong to the player, and the test could not have seen a real difference at this data size.",
    "not_stable": "Not stable: a player's odd and even matches do not agree once position is removed.",
    "follows_situation": "Stable, but a placebo is just as stable: it follows the situation or the role, not the player.",
    "team_not_player": "Stable beyond position, but not once the team's match is removed: it belongs to the team's game.",
    "stable_no_link": "A stable player habit, with no shown link to the outcome in other matches.",
    "performance_candidate": "A performance candidate: stable, beyond position and team, ahead of the placebo, and linked to the outcome in matches it was not measured on.",
}


def verdict(res: dict, gate_shift: float, gate: float) -> str:
    if not res["c0"]["enough"]:
        return "insufficient_data"
    b = res["c1"]["b"]
    if not b["passes"]:
        return "not_shown_underpowered" if res["c2"].get(gate_shift, 1.0) < gate else "not_stable"
    if any(p["passes"] and p["r_full"] >= b["r_full"] for p in res["c3"].values()):
        return "follows_situation"
    if not res["c1"]["c"]["passes"]:
        return "team_not_player"
    c4 = res["c4"]
    if c4 is None or not c4["positive"]:
        return "stable_no_link"
    return "performance_candidate"
