"""Derive hls4ml's generated Vitis project/compute-unit name from a model stem.

The build and child-pipeline generator share this rule so generated project
names and artifact paths remain aligned.
"""

from __future__ import annotations

# Keep generated project identifiers compact and stable across pipeline stages.
MAX_PROJECT_STEM_LENGTH = 18 - len("_project")


def derive_project_name(model_stem: str) -> str:
    """Return the HLS project/compute-unit name hls4ml_build.py will generate."""
    proj_stem = (
        model_stem[:MAX_PROJECT_STEM_LENGTH]
        if len(model_stem) > MAX_PROJECT_STEM_LENGTH
        else model_stem
    )
    return f"{proj_stem}_project"
