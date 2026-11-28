"""MatchReport v2 helpers. Sibling of MatchResult (`vamos.match_result.v1.1`); nothing here changes that type.

The JSON Schema is `schemas/match_report_v2.schema.json` (draft 2020-12). Producers load models by registry
name only. A user score cell (`source` `user`, `locked` true) is copied through a model rescore unchanged.
"""
import copy
import json
import re
from pathlib import Path

SCHEMA_ID = "vamos.match_report.v2"
SCHEMA_VERSION = "2.0.0"
MATCH_RESULT_SCHEMA = "vamos.match_result.v1.1"
SCHEMA_PATH = Path(__file__).with_name("schemas") / "match_report_v2.schema.json"

# Counsel gate from the one-shot plan: these three stay off for a US report until they are cleared.
# This is not the whole-match decoder country list in scoring/region_config.py.
GATED_OFF_IN_US = ("line_calls", "ball_speed", "automatic_scoring")
FEATURES = (
    "court",
    "points",
    "rallies",
    "ball",
    "shots",
    "line_calls",
    "ball_speed",
    "automatic_scoring",
    "stats",
    "heatmaps",
    "highlights",
)
# Keys that must not appear anywhere in a report. `name` is allowed on models and court keypoints.
# Whole key, or a _-separated piece. Bare "face" must not match the court key "surface".
FORBIDDEN_KEY = re.compile(
    r"(^|_)(face|faces|embedding|biometric|biometrics|person_name|player_name|full_name|email|phone|gps|"
    r"latitude|longitude|depth|portrait|world_xyz|xyz|intrinsic|extrinsic|camera_matrix)($|_)|(^|_)z(_m)?$",
    re.I,
)


class LockedScoreError(ValueError):
    """A model write tried to replace or unlock a user score."""


def load_schema():
    return json.loads(SCHEMA_PATH.read_text())


def default_feature_flags(region, config=None):
    """Report feature flags for `region`, from the runtime policy in `opencourtvision.policy`.

    EU member states, Spain included, default the three counsel-gated features on. `US` defaults them
    off. Any other value, including an unknown or malformed region, uses that same off set. The report
    `reason` matches the effective bit (`region_default_on` / `region_default_off`), which is what the
    schema allows. Court, points, rallies, ball, shots, stats, heatmaps, and highlights stay on.
    """
    from ..policy import resolve

    decision = resolve(region, config)
    flags = {}
    for name in FEATURES:
        on = decision.allows(name) if name in GATED_OFF_IN_US else True
        flags[name] = {"enabled": on, "reason": "region_default_on" if on else "region_default_off"}
    return flags


def project_locked(current, model_value):
    """Cell to keep when a model rescore arrives.

    A `source: user` object is returned unchanged (it must already be `locked` true). The model cannot
    create a user lock. Model objects are stored with `source` model and `locked` false.
    """
    if isinstance(current, dict) and current.get("source") == "user":
        if current.get("locked") is not True:
            raise LockedScoreError("a user score is stored locked")
        return copy.deepcopy(current)
    if isinstance(model_value, dict) and (model_value.get("source") == "user" or model_value.get("locked") is True):
        raise LockedScoreError("the model cannot write a user lock")
    if isinstance(model_value, dict):
        bad = [k for k in model_value if FORBIDDEN_KEY.search(str(k))]
        if bad:
            raise LockedScoreError(f"forbidden field(s) {bad}")
    out = copy.deepcopy(model_value)
    if isinstance(out, dict):
        out["source"] = "model"
        out["locked"] = False
    return out


_POINT_FIELDS = ("winner", "server_team", "server_player_id", "before", "after")


def apply_model_rescore(scoring, updates):
    """Return a new scoring object. `user_overrides` is copied byte for byte. Locked user cells stay put.

    `updates` may contain `final_sets`, `final_games`, and `points`: a map of point id to a map of
    winner / server_team / server_player_id / before / after model cells.
    """
    if not isinstance(scoring, dict):
        raise TypeError("scoring must be an object")
    overrides = copy.deepcopy(scoring.get("user_overrides"))
    out = copy.deepcopy(scoring)
    published = out["published"]
    for key in ("final_sets", "final_games"):
        if key in updates:
            published[key] = project_locked(published[key], updates[key])
    by_id = {p["point_id"]: p for p in published["points"]}
    for pid, fields in (updates.get("points") or {}).items():
        if pid not in by_id:
            raise KeyError(pid)
        point = by_id[pid]
        for field, model_value in fields.items():
            if field not in _POINT_FIELDS:
                raise LockedScoreError(f"unknown score field {field}")
            point[field] = project_locked(point[field], model_value)
    if out["user_overrides"] != overrides:
        raise LockedScoreError("user overrides were rewritten")
    return out
