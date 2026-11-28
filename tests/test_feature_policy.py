"""Runtime feature policy: region table, unknown fallback, and stages that are not called when off.

    python -m pytest tests/test_feature_policy.py -q
"""
import argparse
import json
from pathlib import Path
from unittest.mock import MagicMock

from jsonschema import Draft202012Validator

from opencourtvision import policy
from opencourtvision.api.match_report import default_feature_flags, load_schema
from opencourtvision.cli import vamos
from opencourtvision.pipeline import add_arguments, run
from opencourtvision.policy import PolicyConfig, accept_manual_score, apply_match_gates, resolve, run_stage

ROOT = Path(__file__).resolve().parents[1]
US_FIXTURE = ROOT / "examples" / "match_report_v2" / "tennis_singles_us.json"
GATED = ("line_calls", "automatic_scoring", "ball_speed", "outputs_3d", "frame_push")


def _spies():
    return {name: MagicMock(name=name, return_value={"status": "enabled", "feature": name}) for name in (*GATED, "manual_score")}


def test_each_region_by_feature():
    us = resolve("US")
    assert us.region == "US" and us.unknown is False and us.fallback is False
    assert us.allows("manual_score") is True
    for feature in ("line_calls", "automatic_scoring", "ball_speed", "outputs_3d", "frame_push"):
        assert us.allows(feature) is False

    for code in ("ES", "es", "FR", "DE", "IT", "PT", "NL", "PL", "SE", "IE"):
        decision = resolve(code)
        assert decision.region == code.strip().upper()
        assert decision.unknown is False and decision.fallback is False
        assert decision.allows("line_calls") and decision.allows("automatic_scoring") and decision.allows("ball_speed")
        assert decision.allows("manual_score") is True
        assert decision.allows("outputs_3d") is False and decision.allows("frame_push") is False

    for code in ("GB", "UK", "JP", "ROW", "AU", "EU"):
        decision = resolve(code)
        assert decision.fallback is True and decision.region == "US"
        assert decision.enabled == us.enabled


def test_unknown_region_uses_the_us_set():
    us = resolve("US").enabled
    for region in (None, "", "  ", "USA", "12", "??"):
        decision = resolve(region)
        assert decision.unknown is True
        assert decision.fallback is True
        assert decision.region == "US"
        assert decision.enabled == us
        assert default_feature_flags(region) == default_feature_flags("US")


def test_gentil_override_holds_line_calls_and_the_stage_is_not_called():
    held = PolicyConfig(overrides={"ES": {"line_calls": False}, "*": {"ball_speed": False}})
    decision = resolve("ES", held)
    assert decision.allows("line_calls") is False
    assert decision.allows("ball_speed") is False
    assert decision.allows("automatic_scoring") is True
    assert decision.overridden == ("ball_speed", "line_calls")
    spy = MagicMock(return_value={"status": "enabled", "calls": [{"call": "in"}]})
    result = run_stage(decision, "line_calls", spy)
    spy.assert_not_called()
    assert result.invoked is False
    assert result.section == {"status": "disabled", "reason": "region_default_off"}
    forced = PolicyConfig(overrides={"*": {"outputs_3d": True, "frame_push": True, "manual_score": False}})
    locked = resolve("ES", forced)
    assert locked.allows("outputs_3d") is False
    assert locked.allows("frame_push") is False
    assert locked.allows("manual_score") is True


def test_disabled_stage_is_never_invoked_and_an_enabled_stage_is():
    us_spies = _spies()
    us = apply_match_gates(resolve("US"), us_spies)
    for feature in GATED:
        assert us[feature].invoked is False
        us_spies[feature].assert_not_called()
        assert us[feature].section == {"status": "disabled", "reason": "region_default_off"}
    assert us["manual_score"].invoked is True
    us_spies["manual_score"].assert_called_once()

    es_spies = _spies()
    es = apply_match_gates(resolve("ES"), es_spies)
    for feature in ("line_calls", "automatic_scoring", "ball_speed", "manual_score"):
        assert es[feature].invoked is True
        es_spies[feature].assert_called_once()
    for feature in ("outputs_3d", "frame_push"):
        assert es[feature].invoked is False
        es_spies[feature].assert_not_called()


def test_manual_score_is_kept_when_inferred_scoring_is_off():
    assert accept_manual_score("6-4 6-3") == "6-4 6-3"
    assert resolve("US").allows("manual_score") is True
    assert resolve(None).allows("manual_score") is True
    assert resolve("US").allows("automatic_scoring") is False


def test_us_fixture_still_validates():
    report = json.loads(US_FIXTURE.read_text())
    Draft202012Validator(load_schema()).validate(report)
    assert report["line_calls"]["status"] == "disabled"
    assert report["ball_speed"]["status"] == "disabled"
    assert report["scoring"]["automatic"]["status"] == "disabled"
    assert report["region"]["features"] == default_feature_flags("US")
    for point in report["scoring"]["published"]["points"]:
        if point["winner"]["state"] == "measured":
            assert point["winner"]["source"] == "user" and point["winner"]["locked"] is True


def test_cli_region_is_explicit_and_does_not_touch_the_video(capsys):
    code = vamos.main(["analyze", "--region", "US", "--final", "6-4 6-3", "--policy-only"])
    assert code == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "vamos.feature_policy.v1"
    assert doc["policy"]["region"] == "US"
    assert doc["policy"]["enabled"]["automatic_scoring"] is False
    assert doc["policy"]["enabled"]["line_calls"] is False
    assert doc["policy"]["enabled"]["ball_speed"] is False
    assert doc["manual_score"] == "6-4 6-3"
    text = Path(policy.__file__).read_text().lower()
    for needle in ("geoloc", "ip-api", "urllib", "requests", "socket"):
        assert needle not in text


def test_pipeline_does_not_invoke_gated_stages_for_us(clips, tmp_path, monkeypatch):
    called = []

    def score(*_a, **_k):
        called.append("automatic_scoring")
        return []

    def lines():
        called.append("line_calls")
        return {"status": "enabled", "calls": []}

    def speed():
        called.append("ball_speed")
        return {"status": "enabled", "caps": {"serve_kmh": 260, "rally_kmh": 200}, "samples": []}

    def banned():
        called.append("banned")
        raise AssertionError("3D or frame push ran")

    monkeypatch.setattr("opencourtvision.pipeline.score_timeline", score)
    monkeypatch.setattr(policy, "produce_line_calls", lines)
    monkeypatch.setattr(policy, "produce_ball_speed", speed)
    monkeypatch.setattr(policy, "produce_outputs_3d", banned)
    monkeypatch.setattr(policy, "produce_frame_push", banned)
    args = add_arguments(argparse.ArgumentParser()).parse_args(
        [clips["match_sim"]["mp4"], "--final", "6-4 6-3", "--work", str(tmp_path), "--region", "US"])
    rep = run(args)
    assert called == []
    assert rep["gated_stages"]["automatic_scoring"] == {"invoked": False, "status": "disabled"}
    assert rep["gated_stages"]["line_calls"]["invoked"] is False
    assert rep["gated_stages"]["ball_speed"]["invoked"] is False
    assert rep["gated_stages"]["outputs_3d"]["invoked"] is False
    assert rep["gated_stages"]["frame_push"]["invoked"] is False
    assert rep["feature_policy"]["region"] == "US"
    assert not (tmp_path / "score_timeline.csv").exists()
    assert rep["games"]["n_games"] > 0


def test_pipeline_runs_inferred_scoring_for_spain(clips, tmp_path, monkeypatch):
    called = []

    def score(*_a, **_k):
        called.append("automatic_scoring")
        return []

    monkeypatch.setattr("opencourtvision.pipeline.score_timeline", score)
    work = tmp_path / "es"
    args = add_arguments(argparse.ArgumentParser()).parse_args(
        [clips["match_sim"]["mp4"], "--final", "6-4 6-3", "--work", str(work), "--region", "ES"])
    rep = run(args)
    assert called == ["automatic_scoring"]
    assert rep["gated_stages"]["automatic_scoring"]["invoked"] is True
    assert (work / "score_timeline.csv").exists()
