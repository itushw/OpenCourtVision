"""Public model registry: bring-your-own files, no downloads, no copyleft weights.

Also locks the one-shot country switches. US and an unknown region keep line calls,
inferred scoring, and ball speed off. Spain keeps them on. This test does not change
those switches.
"""
from pathlib import Path

import pytest

from opencourtvision.models.registry import RegistryError, load_registry, prepare
from opencourtvision.policy import resolve

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "models" / "registry.yaml"
NOTICE = ROOT / "NOTICE"


def test_registry_loads_and_notice_names_every_model():
    reg = load_registry(REGISTRY)
    assert reg["schema"] == "ocv.model_registry.v1"
    ids = [row["id"] for row in reg["models"]]
    assert ids == [
        "tracknetv3", "osnet-x1-0", "rf-detr-nano", "mediapipe-pose",
        "mlx-whisper", "yolo11-pose", "boxmot", "yastrebksv-tracknet",
    ]
    text = REGISTRY.read_text() + NOTICE.read_text()
    for row in reg["models"]:
        assert row["id"] in text
        assert "http://" not in str(row) and "https://" not in str(row)
        assert row["public_bundle"] is False


def test_copyleft_and_research_weights_are_refused(tmp_path):
    blob = tmp_path / "weights.bin"
    blob.write_bytes(b"not-a-real-weight")
    with pytest.raises(RegistryError):
        prepare("yolo11-pose", weights_path=blob)
    with pytest.raises(RegistryError):
        prepare("boxmot")
    with pytest.raises(RegistryError):
        prepare("osnet-x1-0", weights_path=blob)
    with pytest.raises(RegistryError):
        prepare("yastrebksv-tracknet", weights_path=blob)


def test_bring_your_own_local_file_only(tmp_path):
    reg = load_registry(REGISTRY)
    missing = prepare("tracknetv3", registry=reg)
    assert missing["weights"] is None and missing["public_bundle"] is False
    blob = tmp_path / "TrackNet_best.pt"
    blob.write_bytes(b"local-file")
    got = prepare("tracknetv3", weights_path=blob, registry=reg)
    assert got["weights"] == str(blob)
    with pytest.raises(RegistryError):
        prepare("tracknetv3", weights_path=tmp_path / "absent.pt", registry=reg)


def test_country_gates_are_unchanged():
    us = resolve("US")
    unknown = resolve(None)
    spain = resolve("ES")
    for decision in (us, unknown):
        assert decision.allows("line_calls") is False
        assert decision.allows("automatic_scoring") is False
        assert decision.allows("ball_speed") is False
        assert decision.allows("outputs_3d") is False
        assert decision.allows("frame_push") is False
        assert decision.allows("manual_score") is True
    assert spain.allows("line_calls") is True
    assert spain.allows("automatic_scoring") is True
    assert spain.allows("ball_speed") is True
    assert spain.allows("outputs_3d") is False
