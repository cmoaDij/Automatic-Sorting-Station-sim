"""Recover a shared photogrammetric frame for the SDGS phone photographs."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import pycolmap


def reconstruct(source, output):
    output.mkdir(parents=True, exist_ok=False)
    images = output / "images"
    images.mkdir()
    records = []
    for path in sorted(source.glob("*.jpg")):
        rgb = cv2.imread(str(path))
        rotated = rgb.shape[0] > rgb.shape[1]
        if rotated:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        name = f"sdgs_{path.stem.split('_')[-2]}.jpg"
        rgb = cv2.resize(rgb, (1600, 1200), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(images / name), rgb, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError(images / name)
        records.append(
            dict(
                image=name,
                source=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rotated_clockwise=rotated,
            )
        )
    (output / "photos.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")
    db = output / "sfm.db"
    cpu = pycolmap.Device.cpu
    pycolmap.extract_features(
        db, images, camera_mode=pycolmap.CameraMode.SINGLE, extraction_options={"num_threads": 8}, device=cpu
    )
    pycolmap.match_exhaustive(db, matching_options={"num_threads": 8}, device=cpu)
    sparse = output / "sparse"
    sparse.mkdir()
    models = pycolmap.incremental_mapping(db, images, sparse, options={"num_threads": 8, "random_seed": 19})
    for i, model in models.items():
        print(i, model.summary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reconstruct(args.source, args.output)
