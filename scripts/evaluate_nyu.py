"""Compara as regras da POC em um grupo do piloto NYU Depth V2."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from mobility_risk.attention import AttentionConfig, analyze_attention
from mobility_risk.cli import render_overlay
from mobility_risk.depth import METRIC_MODEL_ID, load_estimator
from mobility_risk.objects import ObjectConfig, analyze_objects, load_segmenter, roi_geometry
from mobility_risk.occupancy import OccupancyConfig, analyze_occupancy

if __package__:
    from .audit_nyu import audit_references, load_references
else:
    from audit_nyu import audit_references, load_references


def match_chairs(masks, predictions, minimum_iou=0.5):
    pairs = []
    for instance_id, mask in masks.items():
        for index, prediction in enumerate(predictions):
            union = np.count_nonzero(mask | prediction.mask)
            iou = np.count_nonzero(mask & prediction.mask) / union
            if iou >= minimum_iou:
                pairs.append((iou, instance_id, index))
    matches, used = {}, set()
    for iou, instance_id, index in sorted(pairs, reverse=True):
        if instance_id not in matches and index not in used:
            matches[instance_id] = (index, iou)
            used.add(index)
    return matches


def compare_decision(reference, status, accepted):
    if reference is None:
        return "referencia_indeterminada"
    if status == "inconclusivo":
        return "inconclusivo_com_alvo" if reference else "inconclusivo_sem_alvo"
    if reference:
        return "verdadeiro_positivo" if accepted else "falso_negativo"
    return "falso_positivo" if accepted else "verdadeiro_negativo"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def evaluate(pilot, output, segment_model, device, split="development"):
    manifest = json.loads((pilot / "manifest.json").read_text(encoding="utf-8"))
    frames = [frame for frame in manifest["frames"] if frame["split"] == split]
    if not frames or output.exists():
        raise ValueError(f"É preciso ter quadros no grupo {split} e um destino novo.")
    chair_id, = (int(key) for key, name in manifest["class_names_by_id"].items() if name == "chair")
    metric = ObjectConfig()
    occupancy = OccupancyConfig()
    attention = AttentionConfig()
    segment, segmentation_info = load_segmenter(segment_model, device)
    estimate, depth_device = load_estimator(device, METRIC_MODEL_ID)
    outcomes = {name: Counter() for name in ("occupancy", "attention", "objects")}
    instance_counts = {name: Counter() for name in outcomes}
    outcomes_rows, chair_rows = [], []
    measured_pixels, absolute_sum, signed_sum = 0, 0.0, 0.0
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".evaluate-nyu-") as temp:
        staged = Path(temp) / "comparison"
        staged.mkdir()
        for index, frame in enumerate(frames, 1):
            folder = pilot / frame["directory"]
            with Image.open(folder / "rgb.png") as source:
                image = source.convert("RGB")
            labels, ids, depth, valid = load_references(folder)
            refs = audit_references(labels, ids, depth, valid, chair_id, metric)
            masks = {item["instance_id"]: (labels == chair_id) & (ids == item["instance_id"]) for item in refs}
            predictions = segment(image)
            chairs = [item for item in predictions if item.class_name == "chair"]
            confident = [item for item in chairs if item.confidence >= metric.min_confidence]
            matches = match_chairs(masks, confident)
            inferred = estimate(image)
            roi = roi_geometry(labels.shape)["roi"]
            spatial_report, spatial_mask = analyze_occupancy(labels.shape, chairs, occupancy)
            attention_report, attention_mask, _ = analyze_attention(labels.shape, chairs, attention)
            metric_report, _, metric_mask, _ = analyze_objects(inferred, chairs, metric)
            reports = {"occupancy": (spatial_report, spatial_mask), "attention": (attention_report, attention_mask),
                       "objects": (metric_report, metric_mask)}
            frontal = any(item["frontal"] for item in refs)
            proximity = {item["reference_proximity"] for item in refs}
            near = True if "proxima" in proximity else None if "indeterminada" in proximity else False
            accepted_by_rule = {}
            for name, (report, _) in reports.items():
                accepted = {i for i, item in enumerate(
                    obj for obj in report["objects"] if obj["segmentation_confidence"] >= metric.min_confidence
                ) if item["alert"]}
                accepted_by_rule[name] = accepted
                target = near if name == "objects" else frontal
                outcome = compare_decision(target, report["status"], bool(accepted))
                outcomes[name][outcome] += 1
                outcomes_rows.append({
                    "frame_id": frame["frame_id"], "scene": frame["scene"], "rule": name,
                    "frontal_reference": frontal, "near_reference": near, "status": report["status"],
                    "outcome": outcome, "chairs_predicted_above_confidence": len(confident),
                    "chairs_triggered": len(accepted),
                    "triggered_without_matching_annotation": len(accepted - {p for p, _ in matches.values()}),
                })
            for item in refs:
                instance_id = item["instance_id"]
                match = matches.get(instance_id)
                prediction_index, iou = match if match is not None else (None, None)
                measured = masks[instance_id] & roi & valid
                errors = inferred[measured].astype(np.float64) - depth[measured] if item["frontal"] else np.array([])
                if errors.size:
                    measured_pixels += errors.size
                    absolute_sum += np.abs(errors).sum()
                    signed_sum += errors.sum()
                alerts = {f"{name}_matched_alert": prediction_index in accepted for name, accepted in accepted_by_rule.items()}
                for name in reports:
                    if item["frontal"]:
                        instance_counts[name]["frontal_chairs"] += 1
                        instance_counts[name]["matched_frontal_chairs"] += match is not None
                        instance_counts[name]["frontal_chairs_with_matched_alert"] += alerts[f"{name}_matched_alert"]
                chair_rows.append({
                    "frame_id": frame["frame_id"], **item, "matched_mask_iou": iou, **alerts,
                    "depth_pixel_count": errors.size,
                    "depth_mae_m": float(np.abs(errors).mean()) if errors.size else None,
                    "depth_bias_m": float(errors.mean()) if errors.size else None,
                })
            if spatial_report["diagnostics"]["occupying_instance_count"] != attention_report["diagnostics"]["triggering_instance_count"] or frontal:
                example = staged / "examples" / f"frame-{frame['frame_id']:04d}"
                example.mkdir(parents=True)
                for name, (report, mask) in reports.items():
                    render_overlay(image, mask, report, metric.min_confidence).save(example / f"{name}.png")
            print(f"[{index}/{len(frames)}] {frame['scene']}", flush=True)
        write_csv(staged / "decisions.csv", outcomes_rows)
        if chair_rows:
            write_csv(staged / "chairs.csv", chair_rows)
        summary = {
            "images": len(frames), "split": split, "dataset_sha256": manifest["source_sha256"],
            "class": "chair", "mask_iou_min": 0.5, "segmentation": segmentation_info,
            "depth_model": METRIC_MODEL_ID, "depth_device": depth_device,
            "configs": {name: vars(config) for name, config in
                        (("objects", metric), ("occupancy", occupancy), ("attention", attention))},
            "frame_outcomes": outcomes, "frontal_instance_results": instance_counts,
            "depth_on_annotated_frontal_chairs": {
                "valid_reference_pixels": measured_pixels,
                "mae_m": float(absolute_sum / measured_pixels) if measured_pixels else None,
                "bias_m": float(signed_sum / measured_pixels) if measured_pixels else None,
            },
        }
        (staged / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        staged.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("outputs/datasets/nyu-depth-v2/pilot"))
    parser.add_argument("--split", choices=("development", "evaluation"), default="development")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--segment-model", type=Path, default=Path("outputs/models/yolo11n-seg.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    output = args.output or Path("outputs/datasets/nyu-depth-v2") / f"{args.split}-comparison"
    summary = evaluate(args.pilot, output, args.segment_model, args.device, args.split)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
