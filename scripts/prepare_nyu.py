"""Exporta fotografias e referências alinhadas do NYU Depth V2 rotulado."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from PIL import Image


def matlab_strings(source, name):
    return [
        np.asarray(source[ref], dtype="<u2").tobytes().decode("utf-16-le").rstrip("\x00")
        for ref in source[name][...].ravel()
    ]


def select_frames(scenes, development_count, evaluation_count, seed):
    by_scene = {}
    for index, scene in enumerate(scenes):
        by_scene.setdefault(scene, []).append(index)
    if development_count < 1 or evaluation_count < 1:
        raise ValueError("Os dois grupos precisam de pelo menos uma imagem.")
    if development_count + evaluation_count > len(by_scene):
        raise ValueError(f"A seleção de um quadro por cena permite até {len(by_scene)} imagens.")
    rng = random.Random(seed)
    ordered = sorted(by_scene)
    rng.shuffle(ordered)
    boundary = development_count + evaluation_count
    return {
        "development": [rng.choice(by_scene[scene]) for scene in ordered[:development_count]],
        "evaluation": [rng.choice(by_scene[scene]) for scene in ordered[development_count:boundary]],
    }


def export_frame(source, index, directory):
    directory.mkdir(parents=True)
    # O HDF5 expõe os eixos MATLAB invertidos: C,W,H e W,H por quadro.
    rgb = source["images"][index].transpose(2, 1, 0)
    depth = source["rawDepths"][index].T
    valid = np.isfinite(depth) & (depth > 0)
    Image.fromarray(rgb).save(directory / "rgb.png")
    np.save(directory / "depth_raw_m.npy", depth)
    np.save(directory / "depth_valid.npy", valid)
    np.save(directory / "labels.npy", source["labels"][index].T)
    np.save(directory / "instances.npy", source["instances"][index].T)
    return float(valid.mean())


def prepare(source_path, output, development_count, evaluation_count, seed):
    if output.exists():
        raise FileExistsError(f"O destino já existe: {output}. Escolha uma nova pasta.")
    with h5py.File(source_path, "r") as source:
        scenes = matlab_strings(source, "scenes")
        scene_types = matlab_strings(source, "sceneTypes")
        names = matlab_strings(source, "names")
        frame_count, channels, width, height = source["images"].shape
        if channels != 3 or len(scenes) != frame_count or len(scene_types) != frame_count:
            raise ValueError("Dimensões incompatíveis entre imagens e metadados.")
        for key in ("rawDepths", "labels", "instances"):
            if source[key].shape != (frame_count, width, height):
                raise ValueError(f"Dimensões incompatíveis no campo {key}.")
        selection = select_frames(scenes, development_count, evaluation_count, seed)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".nyu-") as temp:
            staged = Path(temp) / "sample"
            rows = []
            for split, indices in selection.items():
                for index in sorted(indices):
                    path = Path(split) / f"frame-{index + 1:04d}"
                    valid_fraction = export_frame(source, index, staged / path)
                    rows.append({
                        "frame_id": index + 1, "split": split, "scene": scenes[index],
                        "scene_type": scene_types[index], "directory": path.as_posix(),
                        "depth_valid_fraction": valid_fraction,
                    })
            checksum = hashlib.sha256()
            with source_path.open("rb") as dataset:
                for chunk in iter(lambda: dataset.read(1024 * 1024), b""):
                    checksum.update(chunk)
            manifest = {
                "source": str(source_path), "source_sha256": checksum.hexdigest(),
                "sampling": "one_frame_per_scene", "seed": seed,
                "class_names_by_id": {0: None, **dict(enumerate(names, start=1))},
                "frames": rows,
            }
            (staged / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            staged.rename(output)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    dataset = Path("outputs/datasets/nyu-depth-v2")
    parser.add_argument("--source", type=Path, default=dataset / "nyu_depth_v2_labeled.mat")
    parser.add_argument("--output", type=Path, default=dataset / "pilot")
    parser.add_argument("--development", type=int, default=40)
    parser.add_argument("--evaluation", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        rows = prepare(args.source, args.output, args.development, args.evaluation, args.seed)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Erro ao preparar NYU Depth V2: {exc}\n")
    print(f"{len(rows)} imagens exportadas para {args.output.resolve()}")


if __name__ == "__main__":
    main()
