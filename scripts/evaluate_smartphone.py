"""Avalia a ocupação frontal em fotografias de smartphone com anotação manual."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageOps

from mobility_risk.cli import render_overlay
from mobility_risk.objects import load_segmenter
from mobility_risk.occupancy import OccupancyConfig, analyze_occupancy


BOX_FIELDS = ("left", "top", "right", "bottom")
FIELDS = ("foto", "ambiente", "situacao", "alvo_frontal", *BOX_FIELDS)
MIN_IOU = 0.5


def load_photo(path):
    content = path.read_bytes()
    with Image.open(io.BytesIO(content)) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image, hashlib.sha256(content).hexdigest()


def read_collection(csv_path):
    records, errors, names, hashes = [], [], set(), set()
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("Colunas esperadas: " + ", ".join(FIELDS))
        for line, row in enumerate(reader, start=2):
            try:
                name = (row["foto"] or "").strip()
                if not name or Path(name).name != name or name in names:
                    raise ValueError("informe um nome de arquivo único na pasta da planilha")
                names.add(name)
                target = (row["alvo_frontal"] or "").strip().lower()
                if target not in ("sim", "nao"):
                    raise ValueError(f"{name}: preencha alvo_frontal com sim ou nao")
                coords = [(row[field] or "").strip() for field in BOX_FIELDS]
                if target == "nao" and any(coords):
                    raise ValueError(f"{name}: deixe as quatro coordenadas vazias quando o alvo for nao")
                if target == "sim" and not all(coords):
                    raise ValueError(f"{name}: preencha as quatro coordenadas da cadeira")
                box = tuple(map(int, coords)) if target == "sim" else None
                image, digest = load_photo(csv_path.parent / name)
                if min(image.size) < 16:
                    raise ValueError(f"{name}: imagem menor que 16 × 16")
                if digest in hashes:
                    raise ValueError(f"{name}: imagem idêntica a outra da coleta")
                hashes.add(digest)
                if box:
                    left, top, right, bottom = box
                    if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height):
                        raise ValueError(f"{name}: caixa inválida para imagem de {image.width} × {image.height}")
                records.append({"foto": name, "ambiente": row["ambiente"], "situacao": row["situacao"],
                                "alvo_frontal": target, "box": box, "image_sha256": digest})
            except (OSError, ValueError) as exc:
                errors.append(f"Linha {line}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))
    if not records:
        raise ValueError("A coleta está vazia.")
    return records


def box_iou(a, b):
    overlap_width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    overlap_height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = overlap_width * overlap_height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def score_alerts(reference, report):
    boxes = [tuple(item["bbox_pixels"][field] for field in BOX_FIELDS)
             for item in report["objects"] if item["alert"]]
    best_iou = max((box_iou(reference, box) for box in boxes), default=0.0) if reference else None
    matched = best_iou is not None and best_iou >= MIN_IOU
    return {
        "status": report["status"], "alvo_sinalizado": matched if reference else None,
        "melhor_iou_caixa": best_iou, "alertas": len(boxes),
        "alertas_fora_do_alvo": len(boxes) - int(matched),
        "inconclusivo": report["status"] == "inconclusivo",
    }


def evaluate(csv_path, records, output, segment_model, device):
    if output.exists():
        raise ValueError(f"O destino já existe: {output}. Escolha outro com --output.")
    config = OccupancyConfig()
    predict, model_info = load_segmenter(segment_model, device)
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".smartphone-") as temp:
        staged = Path(temp) / "comparison"
        (staged / "examples").mkdir(parents=True)
        for index, record in enumerate(records, start=1):
            photo = csv_path.parent / record["foto"]
            image, digest = load_photo(photo)
            if digest != record["image_sha256"]:
                raise ValueError(f"A imagem mudou depois da validação: {photo}")
            chairs = [item for item in predict(image) if item.class_name == "chair"]
            report, mask = analyze_occupancy((image.height, image.width), chairs, config)
            score = score_alerts(record["box"], report)
            overlay = render_overlay(image, mask, report, config.min_confidence)
            if record["box"]:
                left, top, right, bottom = record["box"]
                ImageDraw.Draw(overlay).rectangle((left, top, right - 1, bottom - 1),
                                                 outline="lime", width=4)
            overlay_path = f"examples/{index:03d}-{photo.stem}.png"
            overlay.save(staged / overlay_path)
            rows.append({**record, **score, "overlay": overlay_path})
            print(f"[{index}/{len(records)}] {photo.name}", flush=True)
        with (staged / "decisions.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        targets = [row for row in rows if row["alvo_frontal"] == "sim"]
        summary = {
            "fotos": len(rows), "fotos_com_alvo": len(targets),
            "alvos_sinalizados": sum(row["alvo_sinalizado"] for row in targets),
            "alvos_nao_sinalizados": sum(not row["alvo_sinalizado"] for row in targets),
            "fotos_com_alerta_fora_do_alvo": sum(row["alertas_fora_do_alvo"] > 0 for row in rows),
            "fotos_sem_alvo_com_alerta": sum(row["alvo_frontal"] == "nao" and row["alertas"] > 0 for row in rows),
            "inconclusivas_por_alvo_esperado": Counter(row["alvo_frontal"] for row in rows if row["inconclusivo"]),
            "config": vars(config), "iou_minimo_de_caixas": MIN_IOU, "modelo": model_info,
        }
        (staged / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
        staged.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("fotos/smartphone-avaliacao/anotacoes.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/smartphone-avaliacao"))
    parser.add_argument("--segment-model", type=Path, default=Path("outputs/models/yolo11n-seg.pt"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check", action="store_true", help="Valida fotos e anotações antes da inferência")
    args = parser.parse_args()
    try:
        rows = read_collection(args.annotations)
        if args.check:
            print(f"Coleta válida: {len(rows)} fotos.")
            return
        summary = evaluate(args.annotations, rows, args.output, args.segment_model, args.device)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
