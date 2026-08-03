#!/usr/bin/env python3
"""Fail fast on model names that will exceed the Vitis v++ link-step limit.

v++ rejects a link step when "{model_name}:{compute_unit_name}" exceeds 64
characters. Long model names are a known cause of build failures (see
PR #1376), so this runs in .pre, before any Vivado job burns build time.
"""

import os
from pathlib import Path

MAX_LINK_NAME_LENGTH = 64
ALLOWED_EXTENSIONS = {".h5", ".keras"}


def compute_unit_name(model_name: str) -> str:
    """Mirror the HLS project/compute-unit name hls4ml_build.py will generate."""
    max_stem_len = 18 - len("_project")
    proj_stem = model_name[:max_stem_len] if len(model_name) > max_stem_len else model_name
    return f"{proj_stem}_project"


def selected_model_names(models_dir: Path, test_models: str) -> list[str]:
    """Return the model stems this pipeline run will actually build."""
    requested = [m.strip() for m in test_models.split(",") if m.strip()]
    if requested:
        return [Path(name).stem for name in requested]
    return sorted(
        p.stem
        for p in models_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTENSIONS
    )


def main() -> int:
    models_dir = Path(os.environ.get("MODELS_DIR", "models"))
    test_models = os.environ.get("TEST_MODELS", "")

    if not models_dir.exists():
        print(f"ERROR: models directory not found: {models_dir}")
        return 1

    failed = False
    for model_name in selected_model_names(models_dir, test_models):
        cu_name = compute_unit_name(model_name)
        link_name = f"{model_name}:{cu_name}"
        if len(link_name) > MAX_LINK_NAME_LENGTH:
            print(
                f'ERROR: "{link_name}" is {len(link_name)} characters; '
                f"the Vitis v++ link step requires {MAX_LINK_NAME_LENGTH} or "
                f"fewer (see PR #1376). Shorten the model name {model_name!r}."
            )
            failed = True
        else:
            print(f'OK: "{link_name}" ({len(link_name)} chars)')

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
