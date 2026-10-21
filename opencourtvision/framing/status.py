"""App-facing framing status: five checks, each ok / warn, and one plain-language fix at a time.

    checks = {"steady":    camera still where it was at setup (or re-locked),
              "baselines": near and far baselines fully in the picture,
              "lines":     every court line inside the picture and clearly visible,
              "level":     phone level and high enough for far-court calls,
              "players":   both teams (all four players in doubles) seen on court}

Only one fix is shown at a time, in the order above: a moved phone makes the other checks stale, a missing baseline
usually also cuts a sideline, and players are the last thing worth nagging about. In live mode a check only turns to
warn after its warning held for DEBOUNCE checks (Verdict.shown), so one bad frame never makes the screen blink.
"""

CHECKS = ("steady", "baselines", "lines", "level", "players")

_ACTION = dict(top="Tilt the phone up", bottom="Tilt the phone down", left="Turn the phone left", right="Turn the phone right")
_BACK = "Move the phone back or switch to 0.5x"


def _edge(cut, corners):
    """The edge to fix first for these cut corners: both opposite edges -> None (zoom out), else the largest overshoot."""
    over = {}
    for c in corners:
        for e, px in cut.get("over_px", {}).get(c, {}).items(): over[e] = max(over.get(e, 0.0), px)
    if not over: return "back"
    if {"left", "right"} <= set(over) or {"top", "bottom"} <= set(over): return "back"
    return max(over, key=over.get)


def _baselines_fix(cut):
    out = cut.get("corners", [])
    near = [c for c in out if c.startswith("near")]; far = [c for c in out if c.startswith("far")]
    if near and far:
        e = _edge(cut, out)
        return f"{_BACK}, both baselines don't fit." if e == "back" else f"{_ACTION[e]}, the near and far baselines are cut off."
    which, cs = ("far baseline", far) if far else ("near baseline", near)
    e = _edge(cut, cs)
    if e == "back": return f"{_BACK}, the {which} doesn't fit."
    return f"{_ACTION[e]}, the {which} is cut off."


def _lines_fix(cut, unclear):
    out = cut.get("corners", [])
    if out:
        left = [c for c in out if c.endswith("left")]; right = [c for c in out if c.endswith("right")]
        if left and right: return f"{_BACK}, the court is too wide for the picture."
        side, cs = ("left", left) if left else ("right", right)
        e = _edge(cut, cs)
        return f"{_BACK}, the {side} sideline doesn't fit." if e == "back" else f"{_ACTION[e]}, the {side} sideline is cut off."
    if unclear: return "Can't see the court lines clearly. Wipe the lens or turn away from the glare."
    return None


def summarise(v, live=False, p=None):
    """Verdict -> (checks dict, the one fix to show or None)."""
    active = set(v.shown if live else v.warnings)
    info, cut = v.info or {}, v.cut or {}
    out_c = cut.get("corners", []) if "court_cut_off" in active else []
    c = {k: dict(status="ok", fix=None) for k in CHECKS}
    if "camera_moved" in active:
        c["steady"] = dict(status="warn", fix="The phone moved. Put it back where it was, or tap Re-lock if the new spot is good.")
    if out_c:
        c["baselines"] = dict(status="warn", fix=_baselines_fix(cut))
    if out_c or "lines_unclear" in active:
        c["lines"] = dict(status="warn", fix=_lines_fix(cut if out_c else {}, "lines_unclear" in active))
    if "too_low_or_tilted" in active:
        if info.get("tilted"):
            fix = f"Level the phone, it's tilted about {abs(info.get('roll_deg', 0)):.0f}°."
        else:
            fix = "Raise the phone, it's too low to see the far court well."
        c["level"] = dict(status="warn", fix=fix)
    far, near = "far_team_missing" in active, "near_team_missing" in active
    if "lines_unclear" in active or "camera_moved" in active:
        far = near = False                               # a soft / moved picture explains missed players: one cause, one fix
    if far or near:
        if far and near: fix = "Can't see any players on court yet."
        elif far: fix = "Can't see the far players. Make sure the far side of the court is in the picture."
        else: fix = "Can't see the near players. Tilt the phone down a little."
        c["players"] = dict(status="warn", fix=fix)
    first = next((c[k]["fix"] for k in CHECKS if c[k]["status"] == "warn"), None)
    return c, first
