"""DINOv2 encoder-name compatibility across anomalib versions.

anomalib <= 2.4 builds the DINOv2 backbone with its custom DinoV2Loader, which only knows
the legacy ``dinov2_*`` names; anomalib >= 2.5 builds it through timm, which only knows the
timm names (``vit_small_patch14_dinov2`` and friends). Configs and checkpoints written against
either stack must keep working on both, so the legacy names are mapped to their timm
equivalents when the installed anomalib resolves encoders through timm.
"""

from __future__ import annotations

# Legacy DinoV2Loader name -> timm model name. The timm default pretrained tag lives in the
# HF repo ``timm/<name>.lvd142m``, which is what the GoFactory backbone prefetch pins.
LEGACY_TO_TIMM_ENCODERS = {
    "dinov2_vit_small_14": "vit_small_patch14_dinov2",
    "dinov2_vit_base_14": "vit_base_patch14_dinov2",
    "dinov2_vit_large_14": "vit_large_patch14_dinov2",
}

# anomalib switched the DINO backbone from DinoV2Loader to timm in 2.5.
_TIMM_ENCODER_SINCE = (2, 5)


def _parse_version(value: str) -> tuple[int, int]:
    parts = str(value).split("+")[0].split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return (0, 0)


def _installed_anomalib_version() -> tuple[int, int]:
    import anomalib  # lazy: keeps this module importable without anomalib installed

    return _parse_version(anomalib.__version__)


def resolve_encoder_name(encoder_name: str, *, anomalib_version: str | tuple[int, int] | None = None) -> str:
    """Return the encoder name the installed anomalib can build.

    ``anomalib_version`` may be given as a version string or (major, minor) tuple for tests;
    otherwise the installed anomalib's version is read.
    """
    name = str(encoder_name)
    timm_name = LEGACY_TO_TIMM_ENCODERS.get(name)
    if timm_name is None:
        return name
    if isinstance(anomalib_version, str):
        version = _parse_version(anomalib_version)
    elif anomalib_version is not None:
        version = tuple(anomalib_version)
    else:
        version = _installed_anomalib_version()
    return timm_name if version >= _TIMM_ENCODER_SINCE else name


# State-dict layouts of the DINOv2 backbone. Checkpoints saved on anomalib <= 2.4 store the
# custom DinoVisionTransformer unnested under ``feature_encoder``; anomalib >= 2.5 nests the
# timm model under ``feature_encoder.feature_extractor``. Parameter names below the backbone
# root are identical (both descend from the same DINOv2 weights), so the layouts are
# interconvertible by a prefix rename. Only apply the remap when the live model actually has
# the nested encoder (``hasattr(feature_encoder, "feature_extractor")``); the rename is
# idempotent, so already-nested keys pass through unchanged.
_ENCODER_SEGMENT = "feature_encoder."
_NESTED_SEGMENT = "feature_extractor."


def remap_legacy_encoder_keys(state_dict: dict) -> dict:
    """Rename unnested (legacy) backbone keys to the nested timm layout; other keys pass through.

    Works at any key depth (e.g. ``model.feature_encoder.blocks.0...`` when loading through the
    Lightning module). The legacy ``mask_token`` buffer has no counterpart in the timm backbone
    and is dropped; it is unused at inference.
    """
    remapped: dict = {}
    for key, value in state_dict.items():
        idx = key.rfind(_ENCODER_SEGMENT)
        if idx >= 0:
            tail = key[idx + len(_ENCODER_SEGMENT) :]
            if not tail.startswith(_NESTED_SEGMENT):
                if tail == "mask_token":
                    continue
                key = key[: idx + len(_ENCODER_SEGMENT)] + _NESTED_SEGMENT + tail
        remapped[key] = value
    return remapped