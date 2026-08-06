"""Derive hls4ml's generated Vitis project/compute-unit name from a model stem.

Single source of truth for a rule three places need to agree on:
hls4ml_build.py (what actually names the generated project),
generate_child_pipeline.py (job names and artifact paths derived from it),
and validate_model_name.py (the pre-flight v++ link-name length check). If
any of them drifts from the others, validate_model_name.py's check stops
predicting what hls4ml_build.py will actually generate.
"""

from __future__ import annotations

# hls4ml's Vitis Unified backend caps generated identifiers; this is the
# stem length budget left after appending "_project" (see PR #1376).
MAX_PROJECT_STEM_LENGTH = 18 - len("_project")


def derive_project_name(model_stem: str) -> str:
    """Return the HLS project/compute-unit name hls4ml_build.py will generate."""
    proj_stem = (
        model_stem[:MAX_PROJECT_STEM_LENGTH]
        if len(model_stem) > MAX_PROJECT_STEM_LENGTH
        else model_stem
    )
    return f"{proj_stem}_project"
