"""Restore and validate generated continuation-stage project files."""

from __future__ import annotations

from pathlib import Path


def relocate_text_file(path: Path, old_root: Path, new_root: Path) -> None:
    """Relocate only occurrences of the recorded Stage 1 output prefix."""
    if not path.exists():
        raise FileNotFoundError(f"Required generated configuration not found: {path}")
    text = path.read_text(encoding="utf-8")
    old_prefix = str(old_root)
    new_prefix = str(new_root)
    relocated = text.replace(old_prefix, new_prefix)
    path.write_text(relocated, encoding="utf-8")
    if old_prefix != new_prefix and old_prefix in path.read_text(encoding="utf-8"):
        raise ValueError(f"Path relocation is incomplete in {path}")


def config_referenced_paths(config_path: Path) -> list[Path]:
    """Return generated source/testbench paths referenced by an HLS config."""
    references: list[Path] = []
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition("=")
        if not separator or key not in {
            "syn.file",
            "syn.file_cflags",
            "tb.file",
            "tb.file_cflags",
        }:
            continue
        references.append(Path(value.split(",", 1)[0]))
    return references


def validate_continuation_project(
    output_dir: Path, project_name: str
) -> tuple[Path, Path, Path]:
    """Validate restored files needed by package, cosim, and implementation."""
    workspace = output_dir / "vitis_workspace"
    hls_work_dir = workspace / project_name
    hls_exec_dir = hls_work_dir / "vitis_unified_project"
    linker_dir = workspace / "system_link"
    required = [
        output_dir / "hls_kernel_config.cfg",
        output_dir / "hls_kernel_config_csim.cfg",
        output_dir / "hls_kernel_config_cosim.cfg",
        output_dir / "firmware",
        output_dir / "myproject_test.cpp",
        output_dir / "tb_data",
        hls_work_dir / "vitis-comp.json",
        hls_exec_dir,
        linker_dir / "link_system.sh",
        linker_dir / "link_system.cfg",
        workspace / "zcu102/tcl_scripts",
        output_dir / "export/axi_stream_driver.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Restored Stage 1 project is incomplete; missing:\n - "
            + "\n - ".join(missing)
        )
    return hls_work_dir, hls_exec_dir, linker_dir
