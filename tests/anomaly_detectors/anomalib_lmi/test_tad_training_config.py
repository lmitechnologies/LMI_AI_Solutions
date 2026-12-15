"""CPU tests for the TolerantAnomalyDINO autosplit adapter (no anomalib import needed)."""

import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[3] / "anomaly_detectors/anomalib_lmi/v2/models/tolerant_anomaly_dino/training_config.py"
)
_spec = importlib.util.spec_from_file_location("tad_training_config", _MODULE_PATH)
training_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(training_config)


class _DummyModel:
    def __init__(self, **kwargs):
        pass


def _touch(root: Path, rel: str, n: int) -> None:
    for i in range(n):
        path = root / rel / f"img_{i:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def _prepare_with_config(tmp_path: Path, data: dict, *, name: str = "cfg") -> tuple[dict, dict]:
    cfg = {
        "model": {"class_name": "TolerantAnomalyDINO", "params": {}},
        "data": data,
        "engine": {"default_root_dir": str(tmp_path / "out")},
    }
    try:
        resolved = training_config.prepare_training_config(_DummyModel, cfg, config_path=tmp_path / f"{name}.yaml")
    except OSError as exc:  # symlink creation needs privileges on Windows
        pytest.skip(f"symlinks unavailable: {exc}")
    manifest = tmp_path / f"out/.tad_auto_split/{name}/split_manifest.json"
    return json.loads(manifest.read_text()), resolved


def _prepare(tmp_path: Path, data: dict) -> dict:
    return _prepare_with_config(tmp_path, data)[0]


def test_good_root_excludes_nested_acceptable_and_reject(tmp_path):
    data_root = tmp_path / "data"
    _touch(data_root, ".", 20)
    _touch(data_root, "acceptable/type_a", 10)
    _touch(data_root, "reject/type_b", 10)

    manifest = _prepare(tmp_path, {"root": str(data_root), "normal_dir": "./"})

    assert manifest["counts"]["good"]["total"] == 20
    assert manifest["counts"]["acceptable"]["total"] == 10
    assert manifest["counts"]["reject"]["total"] == 10
    good_paths = [p for part in manifest["partitions"].values() for p in part["good"]]
    assert not any("acceptable" in Path(p).parts or "reject" in Path(p).parts for p in good_paths)


def test_normal_only_keeps_all_good_by_default(tmp_path):
    data_root = tmp_path / "data"
    _touch(data_root, "train", 20)

    manifest = _prepare(tmp_path, {"root": str(data_root)})

    assert manifest["tolerance_mode"] == "normal_only"
    assert manifest["counts"]["good"] == {"total": 20, "reference": 20, "calibration": 0, "test": 0}


def test_normal_only_holdout_opt_in(tmp_path):
    data_root = tmp_path / "data"
    _touch(data_root, "train", 20)

    manifest = _prepare(tmp_path, {"root": str(data_root), "normal_only_holdout": True})

    counts = manifest["counts"]["good"]
    assert counts["reference"] == 16
    assert counts["calibration"] + counts["test"] == 4

def _three_group_data(tmp_path: Path) -> dict:
    data_root = tmp_path / "data"
    _touch(data_root, "train", 40)
    _touch(data_root, "acceptable/type_a", 20)
    _touch(data_root, "reject/type_b", 20)
    return {"root": str(data_root)}


def test_folded_layout_keeps_splits_and_adds_acceptable_to_normal_bank(tmp_path):
    data = _three_group_data(tmp_path)
    separate, _ = _prepare_with_config(tmp_path, dict(data), name="separate")
    folded, resolved = _prepare_with_config(tmp_path, dict(data, acceptable_layout="folded"), name="folded")

    # Same seed, same partitions: candidates stay paired, and ACCEPTABLE is still reported as its own group.
    assert folded["partitions"] == separate["partitions"]
    assert separate["tolerance_mode"] == "full"
    assert folded["tolerance_mode"] == "reject_only"
    assert folded["acceptable_layout"] == "folded"

    params = resolved["model"]["params"]
    assert params["acceptable_dir"] is None
    assert params["reject_dir"] is not None
    assert params["image_calibration_acceptable_dir"] is not None
    assert params["diagnostic_acceptable_dir"] is not None

    n_ref_acceptable = folded["counts"]["acceptable"]["reference"]
    assert folded["folded_acceptable_references"] == n_ref_acceptable
    bank = Path(resolved["data"]["root"]) / resolved["data"]["normal_dir"]
    names = [p.name for p in bank.rglob("*.png")]
    assert sum(n.startswith(training_config.FOLDED_PREFIX) for n in names) == n_ref_acceptable
    assert len(names) == folded["counts"]["good"]["reference"] + n_ref_acceptable
    assert "acceptable_layout" not in resolved["data"]


def test_auto_layout_trains_as_separate(tmp_path):
    manifest = _prepare(tmp_path, dict(_three_group_data(tmp_path), acceptable_layout="auto"))
    assert manifest["acceptable_layout"] == "separate"
    assert manifest["tolerance_mode"] == "full"


def test_unknown_layout_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="acceptable_layout"):
        _prepare(tmp_path, dict(_three_group_data(tmp_path), acceptable_layout="merged"))
