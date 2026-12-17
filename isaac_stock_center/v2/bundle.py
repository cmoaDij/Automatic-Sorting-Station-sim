"""Pack I3 sources and the real dependencies of every supplied stock USD template."""

import argparse
import subprocess
import tarfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from m2_layout import GEOMETRY, current_routes
from pxr import UsdUtils

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "isaac-stock-center-v2"


def inputs():
    paths = {
        GEOMETRY,
        current_routes(),
        ROOT / "LICENSE",
        ROOT / "AGENTS.md",
        ROOT / "skills/sim-test-short-first/SKILL.md",
    }
    station = ROOT / "isaac_stock_center"
    scenes = ROOT / "outputs/isaac_stock_center_v2/scenes"
    for scene in [station / "station.usdc", station / "v1/visual.usda", *scenes.glob("*.usda")]:
        layers, assets, missing = UsdUtils.ComputeAllDependencies(str(scene))
        if missing:
            raise FileNotFoundError(missing)
        for path in [*(layer.realPath for layer in layers), *assets]:
            # Pack a USDZ as one physical file, including its internal textures.
            paths.add(Path(path.split("[", 1)[0]))
    for directory in (
        "isaac_stock_center",
        "tasks/automatic_sorting_station",
        "mujoco_sim",
        "outputs/isaac_stock_center_v2/orders",
        "outputs/isaac_stock_center_v2/scenes",
    ):
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and not any(
                part.startswith(".") or part == "__pycache__" for part in path.relative_to(ROOT).parts
            ):
                paths.add(path)
    return sorted(p.relative_to(ROOT) for p in paths)


def add_text(target, name, data):
    info = tarfile.TarInfo(f"{PREFIX}/{name}")
    info.size = len(data)
    target.addfile(info, BytesIO(data))


def pack(output):
    revision = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
        if (ROOT / ".git").exists()
        else (ROOT / "BASE_REVISION").read_bytes()
    )
    paths = inputs()
    hashes = [f"{sha256(revision).hexdigest()}  BASE_REVISION\n"]
    with tarfile.open(output, "x:gz", compresslevel=4) as target:
        add_text(target, "BASE_REVISION", revision)
        for path in paths:
            hashes.append(f"{sha256((ROOT / path).read_bytes()).hexdigest()}  {path}\n")
            target.add(ROOT / path, arcname=str(PREFIX / path), recursive=False)
        add_text(target, "FILES.sha256", "".join(hashes).encode())
    print(f"Packed {len(paths)} source and asset files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    pack(parser.parse_args().archive)
