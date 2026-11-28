"""Verifica a disponibilidade de referências para o piloto de cadeiras do NYU."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from mobility_risk.objects import Instance, ObjectConfig, roi_geometry, spatial_evidence


def audit_frame(directory, chair_id, config):
    return audit_references(*load_references(directory), chair_id, config)


def load_references(directory):
    labels = np.load(directory / "labels.npy", allow_pickle=False)
    instance_ids = np.load(directory / "instances.npy", allow_pickle=False)
    depth = np.load(directory / "depth_raw_m.npy", allow_pickle=False)
    valid = np.load(directory / "depth_valid.npy", allow_pickle=False)
    if any(array.shape != labels.shape for array in (instance_ids, depth, valid)):
        raise ValueError(f"Referências desalinhadas em {directory}.")
    return labels, instance_ids, depth, valid


def audit_references(labels, instance_ids, depth, valid, chair_id, config):
    geometry = roi_geometry(labels.shape)
    chairs = labels == chair_id
    results = []
    for instance_id in np.unique(instance_ids[chairs]):
        mask = chairs & (instance_ids == instance_id)
        evidence, inside = spatial_evidence(Instance(mask, "chair", 1.0), int(instance_id),
                                            geometry, config)
        frontal = not evidence["rejection_reasons"]
        size = evidence["roi_pixel_count"]
        measured = depth[inside & valid]
        near = int(np.count_nonzero(measured <= config.max_distance_m))
        status = "fora_do_alvo_frontal"
        if frontal:
            # Limites inferior e superior da fração próxima considerando dados ausentes.
            lower = near / size
            upper = (near + size - measured.size) / size
            if lower >= config.min_near_fraction:
                status = "proxima"
            elif upper < config.min_near_fraction:
                status = "fora_do_limite"
            else:
                status = "indeterminada"
        results.append({
            "instance_id": int(instance_id), "frontal": frontal,
            "roi_fraction": evidence["roi_area_fraction"],
            "valid_depth_fraction": measured.size / size if size else None,
            "median_valid_depth_m": float(np.median(measured)) if measured.size else None,
            "reference_proximity": status,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("outputs/datasets/nyu-depth-v2/pilot"))
    args = parser.parse_args()
    manifest = json.loads((args.pilot / "manifest.json").read_text(encoding="utf-8"))
    chair_id, = (int(key) for key, name in manifest["class_names_by_id"].items() if name == "chair")
    config = ObjectConfig()
    rows = []
    for frame in manifest["frames"]:
        if frame["split"] != "development":
            continue
        chairs = audit_frame(args.pilot / frame["directory"], chair_id, config)
        rows.append({
            "frame_id": frame["frame_id"], "scene": frame["scene"],
            "chair_count": len(chairs),
            "frontal_count": sum(chair["frontal"] for chair in chairs),
            "near_count": sum(chair["reference_proximity"] == "proxima" for chair in chairs),
            "undetermined_count": sum(chair["reference_proximity"] == "indeterminada" for chair in chairs),
            "instances": json.dumps(chairs, ensure_ascii=False),
        })
    if not rows:
        parser.error("O manifesto não contém quadros de desenvolvimento.")
    output = args.pilot / "development-audit.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} fotos | {sum(row['chair_count'] > 0 for row in rows)} com cadeira | "
          f"{sum(row['frontal_count'] > 0 for row in rows)} com cadeira frontal")
    print(f"{sum(row['near_count'] > 0 for row in rows)} com cadeira frontal próxima | "
          f"{sum(row['undetermined_count'] > 0 for row in rows)} com cadeira frontal de proximidade indeterminada")
    print(output.resolve())


if __name__ == "__main__":
    main()
