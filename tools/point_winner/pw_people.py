"""Person boxes for pw_tracks, from RF-DETR Nano (Apache-2.0).

The arrays pw_stages already reads stay the same shape: boxes are (n, 8, 5) xyxy+conf,
keypoints are (n, 8, 17, 3). RF-DETR Nano detects people and does not emit body keypoints,
so those slots stay NaN. kp_arm_up treats a non-finite confidence as "no arm", which is the
same answer it gave when a pose model missed the person.

No AGPL pose package is imported here.
"""
import os

import numpy as np

PERSON_SLOTS = 8
KEYPOINTS = 17


def pack_people(xyxy, conf, class_id, person_id, limit=PERSON_SLOTS):
    """Keep the top `limit` person boxes. Empty input returns empty arrays, not an error."""
    xyxy = np.asarray(xyxy, np.float32).reshape(-1, 4)
    conf = np.asarray(conf, np.float32).reshape(-1)
    class_id = np.asarray(class_id).reshape(-1)
    empty_xy = np.zeros((0, 4), np.float32)
    empty_cf = np.zeros((0,), np.float32)
    if len(conf) == 0 or len(xyxy) == 0:
        return empty_xy, empty_cf
    keep = class_id.astype(int) == int(person_id)
    xyxy, conf = xyxy[keep], conf[keep]
    if len(conf) == 0:
        return empty_xy, empty_cf
    order = np.argsort(-conf)[:limit]
    return xyxy[order], conf[order]


def boxes_from_detection(det, person_id, limit=PERSON_SLOTS):
    return pack_people(det.xyxy, det.confidence, det.class_id, person_id, limit)


def load_rfdetr(weights_dir, device):
    """RF-DETR Nano, same construction as tools/player_id/pid_run.py. Apache-2.0.

    The library reads its checkpoint from the working directory, so this chdirs for the
    constructor only and then restores the caller's directory. It does not import an AGPL package.
    """
    import rfdetr
    from rfdetr.util.coco_classes import COCO_CLASSES

    person = {v: k for k, v in COCO_CLASSES.items()}["person"]
    cwd = os.getcwd()
    os.chdir(weights_dir)
    try:
        model = rfdetr.RFDETRNano(resolution=384, device=device)
    finally:
        os.chdir(cwd)
    return model, person


def detect_batch(model, frames_bgr, person_id, threshold=0.25):
    """BGR uint8 frames -> list of (xyxy, conf) in each frame's own pixels."""
    import cv2
    from PIL import Image

    if not frames_bgr:
        return []
    pils = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames_bgr]
    pred = model.predict(pils if len(pils) > 1 else pils[0], threshold=threshold)
    pred = pred if isinstance(pred, list) else [pred]
    return [boxes_from_detection(det, person_id) for det in pred]


def write_boxes(dest, xyxy, conf, origin=(0.0, 0.0)):
    """Write up to 8 boxes into dest[i] which is (8, 5). Keypoints are left untouched (NaN)."""
    ox, oy = origin
    n = len(conf)
    if n == 0:
        return
    shifted = np.asarray(xyxy, np.float32).copy()
    shifted[:, [0, 2]] += ox
    shifted[:, [1, 3]] += oy
    dest[:n, :4] = shifted
    dest[:n, 4] = conf
