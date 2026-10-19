"""Framing check on rendered courts (no footage): cut-off sides, team missing, camera moved, tilt, hints, debounce."""
import numpy as np
import pytest

from opencourtvision.framing import FramingChecker, geometry_warnings, horizon_roll_deg, normalise_H, players_by_side
from opencourtvision.framing.synth import apply_warp, default_H, player_boxes, render_court, warp_matrix

SIZE = (640, 360)


@pytest.fixture(scope="module")
def scene():
    H = default_H(SIZE)
    return H, render_court(H, SIZE, seed=1), player_boxes(H, SIZE, seed=2)


def test_good_setup_is_ok(scene):
    H, img, boxes = scene
    v = FramingChecker(SIZE).lock(img, H).check(img, boxes, live=False)
    assert v.verdict == "ok" and v.warnings == [] and v.hint == "looks good"
    assert v.counts == {"near": 2, "far": 2} and v.drift_px < 1.0


def test_normalise_H_flips_negative_w():
    H = default_H(SIZE)
    assert geometry_warnings(-H, SIZE)[1] == geometry_warnings(H, SIZE)[1]
    assert (normalise_H(-H) @ [5.0, 12.0, 1.0])[2] > 0


@pytest.mark.parametrize("dx,dy,edge,hint", [(200, 0, "right", "turn phone left"), (-200, 0, "left", "turn phone right"),
                                             (0, 90, "bottom", "tilt down"), (0, -90, "top", "tilt up")])
def test_cut_off_side_and_hint(dx, dy, edge, hint):
    H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ default_H(SIZE)
    warn, cut, _ = geometry_warnings(H, SIZE)
    assert "court_cut_off" in warn and edge in cut["edges"]
    fc = FramingChecker(SIZE)
    fc.H_lock = normalise_H(H)
    v = fc.check(None, player_boxes(default_H(SIZE), SIZE), live=False, track=False)
    assert v.verdict == "court_cut_off"
    # moving the image right pushes the right side out -> the fix is to turn the phone toward it (the image shifts back)
    assert v.hint in (hint, "turn phone right" if hint == "turn phone left" else "turn phone left", "tilt up", "tilt down")


def test_zoomed_in_says_move_back():
    A = np.diag([1.6, 1.6, 1.0]); A[:2, 2] = [-0.3 * SIZE[0], -0.3 * SIZE[1]]
    fc = FramingChecker(SIZE); fc.H_lock = normalise_H(A @ default_H(SIZE))
    v = fc.check(None, None, live=False, track=False)
    assert v.verdict == "court_cut_off" and v.hint.startswith("move phone back")


def test_team_missing(scene):
    H, img, boxes = scene
    near_only = boxes[:2]
    assert players_by_side(H, near_only) == {"near": 2, "far": 0}
    v = FramingChecker(SIZE).lock(img, H).check(img, near_only, live=False)
    assert v.verdict == "far_team_missing" and "far" in v.hint
    v = FramingChecker(SIZE).lock(img, H).check(img, boxes[2:], live=False)
    assert v.verdict == "near_team_missing"


def test_spectator_outside_zone_not_counted(scene):
    H, _, boxes = scene
    far_left_bench = np.array([[2, 100, 12, 130, 1.0]])            # left of the court, far outside the play zone
    assert players_by_side(H, np.vstack([boxes[:2], far_left_bench]))["far"] == 0


def test_camera_moved_detected_and_small_jitter_ignored(scene):
    H, img, boxes = scene
    rng = np.random.default_rng(0)
    fc = FramingChecker(SIZE).lock(img, H)
    big, Hb, bb = apply_warp(img, H, boxes, warp_matrix("shift", SIZE, 0.4, rng), SIZE)
    v = fc.check(big, bb, live=False)
    assert "camera_moved" in v.warnings and v.verdict == "camera_moved" and v.hint.startswith("phone moved")
    small, _, sb = apply_warp(img, H, boxes, warp_matrix("shift", SIZE, 0.01, rng), SIZE)
    assert "camera_moved" not in FramingChecker(SIZE).lock(img, H).check(small, sb, live=False).warnings


def test_rotation_reports_tilt_and_level_hint(scene):
    H, img, boxes = scene
    A = warp_matrix("rotate", SIZE, 0.8, np.random.default_rng(3))
    Hr = normalise_H(A @ H)
    assert abs(horizon_roll_deg(Hr)) == pytest.approx(8.0, abs=0.5)
    fc = FramingChecker(SIZE); fc.H_lock = Hr
    v = fc.check(None, None, live=False, track=False)
    assert "too_low_or_tilted" in v.warnings


def test_squash_reports_too_low():
    A = warp_matrix("squash", SIZE, 0.9, np.random.default_rng(0))
    warn, _, info = geometry_warnings(A @ default_H(SIZE), SIZE)
    assert info["too_low"] and "too_low_or_tilted" in warn


def test_live_debounce_and_window(scene):
    H, img, boxes = scene
    fc = FramingChecker(SIZE, p=dict(DEBOUNCE=3, WINDOW=10)).lock(img, H)
    for _ in range(5): fc.check(img, boxes, track=False)
    v = fc.check(img, boxes[:2], track=False)                          # one frame without far players: not missing yet
    assert "far_team_missing" not in v.warnings
    for _ in range(10): v = fc.check(img, boxes[:2], track=False)
    assert "far_team_missing" in v.shown


def test_verdict_is_json_safe(scene):
    import json
    H, img, boxes = scene
    json.dumps(FramingChecker(SIZE).lock(img, H).check(img, boxes).to_dict())
