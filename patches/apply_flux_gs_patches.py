#!/usr/bin/env python3
"""Apply idempotent build and GPCC patches to an upstream Flux-GS checkout.

Fixes:
1. utils/gpcc_utils.py:
   - Inserts the missing space between --positionQuantisationEnabled=1 and
     --intra_pred_max_node_size_log2=3.
   - Switches --inferredDirectCodingMode=3 (or 1) to 0 to avoid the
     mpeg-pcc-tmc13 v23 decode crash ("bypass buffer exceeded").
2. submodules/{diff-gaussian-rasterization_fluxgs,simple-knn,fused-ssim}:
   - Prepends `#include <cstdint>` to C++/CUDA sources referencing fixed-width
     integer types (required under `-std=c++20` with GCC 12+/13+).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SUBMODULES = (
    "diff-gaussian-rasterization_fluxgs",
    "simple-knn",
    "fused-ssim",
)
SRC_SUFFIXES = {".h", ".hpp", ".cu", ".cpp"}
STDINT_TYPE_RE = re.compile(r"\b(?:u?int(?:8|16|32|64)_t|uintptr_t|intptr_t)\b")
STDINT_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"](?:cstdint|stdint\.h)[>\"]", re.MULTILINE)


def patch_gpcc_utils(flux_gs_dir: Path) -> bool:
    gpcc_path = flux_gs_dir / "utils" / "gpcc_utils.py"
    if not gpcc_path.exists():
        raise FileNotFoundError(f"Missing {gpcc_path}")

    original = gpcc_path.read_text()
    updated = original

    # Missing space between adjacent flags (either literal or Python string concat)
    updated = re.sub(
        r"(--positionQuantisationEnabled=1)(--intra_pred_max_node_size_log2=)",
        r"\1 \2",
        updated,
    )
    updated = re.sub(
        r"(--positionQuantisationEnabled=1)(['\"]\s*\n\s*f?['\"])(--intra_pred_max_node_size_log2=)",
        r"\1 \2\3",
        updated,
    )

    # Disable inferredDirectCodingMode to avoid tmc13 v23 bypass buffer exceeded on decode
    updated = re.sub(
        r"--inferredDirectCodingMode=(?:3|1)\b",
        "--inferredDirectCodingMode=0",
        updated,
    )

    if updated != original:
        gpcc_path.write_text(updated)
        return True
    return False


def patch_cpp20_cstdint(flux_gs_dir: Path) -> list[Path]:
    modified: list[Path] = []
    submodules_root = flux_gs_dir / "submodules"
    for name in SUBMODULES:
        mod_dir = submodules_root / name
        if not mod_dir.exists():
            continue
        for path in sorted(mod_dir.rglob("*")):
            if not path.is_file() or path.suffix not in SRC_SUFFIXES:
                continue
            text = path.read_text(errors="replace")
            if STDINT_INCLUDE_RE.search(text):
                continue
            if not STDINT_TYPE_RE.search(text):
                continue
            path.write_text("#include <cstdint>\n" + text)
            modified.append(path)
    return modified


def apply_patches(flux_gs_dir: Path) -> tuple[bool, list[Path]]:
    gpcc_changed = patch_gpcc_utils(flux_gs_dir)
    cstdint_files = patch_cpp20_cstdint(flux_gs_dir)
    return gpcc_changed, cstdint_files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flux-gs-dir",
        type=Path,
        required=True,
        help="Path to the cloned xiaobiaodu/Flux-GS repository",
    )
    args = parser.parse_args()
    gpcc_changed, cstdint_files = apply_patches(args.flux_gs_dir.resolve())
    print(f"gpcc_utils.py modified: {gpcc_changed}")
    print(f"C++20 <cstdint> added to {len(cstdint_files)} file(s)")
    for f in cstdint_files:
        print(f"  - {f.relative_to(args.flux_gs_dir.resolve())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
