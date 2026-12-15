"""CPU tests for the TAD encoder-name compatibility shim (no torch/anomalib import needed)."""

import importlib.util
import sys
import types
from pathlib import Path

_MODEL_DIR = Path(__file__).resolve().parents[3] / "anomaly_detectors/anomalib_lmi/v2/models/tolerant_anomaly_dino"

# encoder_names is imported relative to the model package, so load it as a throwaway package.
_PACKAGE = "tad_encoder_names_under_test"
if _PACKAGE not in sys.modules:
    _pkg = types.ModuleType(_PACKAGE)
    _pkg.__path__ = [str(_MODEL_DIR)]
    sys.modules[_PACKAGE] = _pkg


def _load(name: str):
    module_name = f"{_PACKAGE}.{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _MODEL_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


encoder_names = _load("encoder_names")


def test_legacy_names_map_to_timm_on_new_anomalib():
    for legacy, timm_name in encoder_names.LEGACY_TO_TIMM_ENCODERS.items():
        assert encoder_names.resolve_encoder_name(legacy, anomalib_version="2.6.0") == timm_name


def test_legacy_names_unchanged_on_old_anomalib():
    for legacy in encoder_names.LEGACY_TO_TIMM_ENCODERS:
        assert encoder_names.resolve_encoder_name(legacy, anomalib_version="2.3.3") == legacy


def test_timm_and_unknown_names_pass_through():
    assert encoder_names.resolve_encoder_name("vit_small_patch14_dinov2", anomalib_version="2.6.0") == "vit_small_patch14_dinov2"
    assert encoder_names.resolve_encoder_name("some_other_encoder", anomalib_version="2.6.0") == "some_other_encoder"


def test_version_string_and_tuple_forms():
    assert encoder_names.resolve_encoder_name("dinov2_vit_small_14", anomalib_version="2.5.1") == "vit_small_patch14_dinov2"
    assert encoder_names.resolve_encoder_name("dinov2_vit_small_14", anomalib_version="2.4.9") == "dinov2_vit_small_14"
    assert encoder_names.resolve_encoder_name("dinov2_vit_small_14", anomalib_version=(2, 5)) == "vit_small_patch14_dinov2"
    assert encoder_names.resolve_encoder_name("dinov2_vit_small_14", anomalib_version=(2, 4)) == "dinov2_vit_small_14"


def test_legacy_encoder_keys_are_remapped_to_nested_layout():
    legacy = {
        "feature_encoder.cls_token": "c",
        "feature_encoder.pos_embed": "p",
        "feature_encoder.mask_token": "m",
        "feature_encoder.patch_embed.proj.weight": "w",
        "feature_encoder.blocks.0.ls1.gamma": "g",
        "feature_encoder.norm.weight": "n",
        "normal_bank": "bank",
    }
    remapped = encoder_names.remap_legacy_encoder_keys(legacy)
    assert "feature_encoder.feature_extractor.cls_token" in remapped
    assert "feature_encoder.feature_extractor.blocks.0.ls1.gamma" in remapped
    assert "feature_encoder.feature_extractor.norm.weight" in remapped
    assert not any(k.endswith("mask_token") for k in remapped)
    assert remapped["normal_bank"] == "bank"
    assert "feature_encoder.cls_token" not in remapped


def test_remap_handles_lightning_prefixed_keys():
    # load_from_checkpoint hands the whole checkpoint dict to the recursion, so backbone keys
    # carry the Lightning ``model.`` prefix; the remap must still nest them correctly.
    prefixed = {
        "model.feature_encoder.blocks.0.ls1.gamma": "g",
        "model.feature_encoder.mask_token": "m",
        "model.normal_bank": "bank",
    }
    remapped = encoder_names.remap_legacy_encoder_keys(prefixed)
    assert "model.feature_encoder.feature_extractor.blocks.0.ls1.gamma" in remapped
    assert not any(k.endswith("mask_token") for k in remapped)
    assert remapped["model.normal_bank"] == "bank"


def test_remap_is_idempotent_and_leaves_nested_keys_alone():
    nested = {
        "feature_encoder.feature_extractor.blocks.0.ls1.gamma": "g",
        "image_topk_tie_break_epsilon": "e",
    }
    assert encoder_names.remap_legacy_encoder_keys(nested) == nested
    once = encoder_names.remap_legacy_encoder_keys({"feature_encoder.norm.weight": "n"})
    assert encoder_names.remap_legacy_encoder_keys(once) == once