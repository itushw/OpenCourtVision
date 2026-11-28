"""RF-DETR person boxes keep the pw_tracks array shape, and the tree does not import the AGPL pose package."""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "point_winner"))
from pw_people import KEYPOINTS, PERSON_SLOTS, pack_people, write_boxes  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SKIP = {".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache", "build", "dist"}


def test_pack_people_keeps_person_boxes_only():
    xy, cf = pack_people(
        [[0, 0, 10, 20], [1, 1, 4, 8], [2, 2, 9, 9]],
        [0.4, 0.9, 0.2],
        [0, 1, 0],
        person_id=0,
    )
    assert list(cf) == [0.4, 0.2]
    assert xy.shape == (2, 4)
    assert xy[0, 2] == 10


def test_pack_people_empty_and_cap():
    xy, cf = pack_people([], [], [], 0)
    assert xy.shape == (0, 4) and cf.shape == (0,)
    conf = np.linspace(0.1, 0.9, 12)
    xy, cf = pack_people(np.arange(48).reshape(12, 4), conf, np.zeros(12), 0)
    assert len(cf) == PERSON_SLOTS
    assert np.isclose(cf[0], conf.max())


def test_write_boxes_offsets_and_leaves_keypoints_empty():
    dest = np.full((PERSON_SLOTS, 5), np.nan, np.float32)
    kp = np.full((PERSON_SLOTS, KEYPOINTS, 3), np.nan, np.float32)
    write_boxes(dest, [[1, 2, 3, 4]], [0.8], origin=(10, 20))
    assert dest[0, 0] == 11 and dest[0, 1] == 22 and dest[0, 4] == 0.8
    assert not np.isfinite(dest[1, 0])
    assert not np.isfinite(kp).any()
    write_boxes(dest, [], [])
    assert dest[0, 4] == 0.8


def test_no_agpl_pose_import_in_tracked_tree():
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP and not d.endswith(".egg-info")]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pyc", ".pt", ".npz"}:
                continue
            text = path.read_text(errors="ignore")
            banned = ("ultra" + "lytics", "YOLO" + "(")
            if any(token in text for token in banned):
                hits.append(str(path.relative_to(ROOT)))
    assert hits == []
