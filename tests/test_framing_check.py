"""Framing check on rendered courts (no footage): cut-off sides, team missing, camera moved, tilt, hints, debounce."""
import numpy as np
import pytest

from opencourtvision.framing import FramingChecker, court_corners_px, geometry_warnings, horizon_roll_deg, normalise_H, players_by_side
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


# --- app-facing checks, line evidence, engine session (v2) ---------------------------------------------------------

def test_checks_all_ok_on_good_setup(scene):
    H, img, boxes = scene
    v = FramingChecker(SIZE).lock(img, H).check(img, boxes, live=False)
    assert set(v.checks) == {"steady", "baselines", "lines", "level", "players"}
    assert all(c["status"] == "ok" and c["fix"] is None for c in v.checks.values()) and v.fix is None
    assert v.info["line_support"] > 0.6 and v.info["lines"]["far_baseline"]["in_frame"] == 1.0


@pytest.mark.parametrize("dy,check,fix", [(-90, "baselines", "Tilt the phone up, the far baseline is cut off."),
                                          (90, "baselines", "Tilt the phone down, the near baseline is cut off.")])
def test_baseline_fix_text(dy, check, fix):
    H = np.array([[1, 0, 0], [0, 1, dy], [0, 0, 1.0]]) @ default_H(SIZE)
    fc = FramingChecker(SIZE); fc.H_lock = normalise_H(H)
    v = fc.check(None, player_boxes(H, SIZE), live=False, track=False)
    assert v.checks[check]["status"] == "warn" and v.fix == fix


def test_sideline_and_zoom_fix_text():
    fc = FramingChecker(SIZE); fc.H_lock = normalise_H(np.array([[1, 0, 200], [0, 1, 0], [0, 0, 1.0]]) @ default_H(SIZE))
    v = fc.check(None, None, live=False, track=False)
    assert v.checks["lines"]["fix"] == "Turn the phone right, the right sideline is cut off."
    A = np.diag([1.6, 1.6, 1.0]); A[:2, 2] = [-0.3 * SIZE[0], -0.3 * SIZE[1]]
    fc.H_lock = normalise_H(A @ default_H(SIZE))
    v = fc.check(None, None, live=False, track=False)
    assert v.fix.startswith("Move the phone back or switch to 0.5x")


def test_tilted_fix_text_and_players_fix(scene):
    H, img, boxes = scene
    fc = FramingChecker(SIZE); fc.H_lock = normalise_H(warp_matrix("rotate", SIZE, 0.8, np.random.default_rng(3)) @ H)
    assert FramingChecker.check(fc, None, None, live=False, track=False).fix == "Level the phone, it's tilted about 8°."
    v = FramingChecker(SIZE).lock(img, H).check(img, boxes[:2], live=False)
    assert v.checks["players"]["status"] == "warn" and v.fix.startswith("Can't see the far players")


def test_blur_is_unclear_lines_not_a_move(scene):
    import cv2
    H, img, boxes = scene
    fc = FramingChecker(SIZE).lock(img, H)
    v = fc.check(cv2.GaussianBlur(img, (0, 0), 4), boxes, live=False)
    assert "camera_moved" not in v.warnings and "lines_unclear" in v.warnings
    assert v.checks["steady"]["status"] == "ok" and v.checks["lines"]["fix"].startswith("Can't see the court lines")


def test_line_report_counts_cut_lines():
    from opencourtvision.framing.check import line_report
    H = np.array([[1, 0, 0], [0, 1, -90], [0, 0, 1.0]]) @ default_H(SIZE)
    r = line_report(H, SIZE)
    assert r["lines"]["far_baseline"]["in_frame"] == 0.0 and r["lines"]["near_baseline"]["in_frame"] == 1.0 and r["support"] is None


def test_bench_people_not_counted_as_players():
    H = default_H(SIZE)
    from opencourtvision.framing.check import NET_Y, _proj
    q, _ = _proj(H, [(-2.5, NET_Y - 1.0)])                    # sitting on the courtside bench by the net post
    b = np.array([[q[0, 0] - 4, q[0, 1] - 20, q[0, 0] + 4, q[0, 1], 0.9]])
    assert players_by_side(H, b) == {"near": 0, "far": 0}


def test_far_roi_covers_far_half():
    from opencourtvision.framing.check import far_roi
    H = default_H(SIZE)
    x0, y0, x1, y1 = far_roi(H, SIZE)
    far = player_boxes(H, SIZE, seed=2)[2:]
    assert all(x0 <= (b[0] + b[2]) / 2 <= x1 and y0 <= b[3] <= y1 for b in far)
    assert far_roi(np.array([[1, 0, 0], [0, 1, -900], [0, 0, 1.0]]) @ H, SIZE) is None


def test_session_api_setup_move_relock(scene):
    import json

    from opencourtvision.framing.api import FramingSession
    H, img, boxes = scene
    big = np.kron(img, np.ones((2, 2), np.uint8))               # the app hands a bigger frame; corners in its pixels
    corners = [tuple(2 * np.array(c[0])) for c in court_corners_px(H).values()]
    s = FramingSession()
    r = s.setup(big, court_corners=corners)
    assert r["schema"] == "vamos.framing.v1" and r["status"] == "ok" and r["fix"] is None
    for _ in range(3): r = s.check(big, 2 * boxes)
    assert r["status"] == "ok" and r["counts"] == {"near": 2, "far": 2}
    moved, _, mb = apply_warp(img, H, boxes, warp_matrix("shift", SIZE, 0.4, np.random.default_rng(0)), SIZE)
    mbig = np.kron(moved, np.ones((2, 2), np.uint8))
    rs = [s.check(mbig, 2 * mb) for _ in range(2)]
    assert rs[0]["checks"]["steady"]["status"] == "ok"          # debounced: one check is not enough
    assert rs[1]["checks"]["steady"]["status"] == "warn" and rs[1]["fix"].startswith("The phone moved")
    s.relock(mbig)
    assert s.check(mbig, 2 * mb)["checks"]["steady"]["status"] == "ok"
    json.dumps(rs[1])


def test_overlay_draws_without_saving(scene):
    from opencourtvision.framing.overlay import draw
    H, img, boxes = scene
    v = FramingChecker(SIZE).lock(img, H).check(img, boxes[:2], live=False)
    out = draw(img, v, boxes[:2])
    assert out.shape == (SIZE[1], SIZE[0], 3) and out.dtype == np.uint8
