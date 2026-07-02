"""
Evalúa la precisión del modelo YOLO en dataset COCO (solo clase persona).

Métricas reportadas:
  - mAP@0.5, mAP@0.5:0.95
  - Precision, Recall, F1
  - Por clase: person

Uso:
  python evaluar_modelo.py
  python evaluar_modelo.py --dataset coco.yaml
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

import config_loader as cfg


def evaluar(dataset: str | None = None, split: str | None = None) -> dict:
    dataset = dataset or cfg.EVAL_DATASET
    split = split or cfg.EVAL_SPLIT

    print(f"\n{'=' * 55}")
    print("  EVALUACIÓN DE PRECISIÓN — CLASE PERSONA")
    print(f"  Modelo: {cfg.MODELO}")
    print(f"  Dataset: {dataset} | split: {split}")
    print(f"  imgsz={cfg.IMGSZ}  conf={cfg.CONF}  iou={cfg.IOU}")
    print(f"{'=' * 55}\n")

    model = YOLO(cfg.MODELO)
    resultados = model.val(
        data=dataset,
        split=split,
        classes=[cfg.CLASE_PERSONA],
        imgsz=cfg.IMGSZ,
        conf=cfg.CONF,
        iou=cfg.IOU,
        verbose=True,
        plots=True,
        project=str(cfg.REPORTE_DIR),
        name="eval_persona",
        exist_ok=True,
    )

    # Extraer métricas principales
    metrics = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "modelo": cfg.MODELO,
        "dataset": dataset,
        "split": split,
        "imgsz": cfg.IMGSZ,
        "conf": cfg.CONF,
        "iou": cfg.IOU,
        "map50": round(float(resultados.box.map50), 4),
        "map50_95": round(float(resultados.box.map), 4),
        "precision": round(float(resultados.box.mp), 4),
        "recall": round(float(resultados.box.mr), 4),
    }

    p, r = metrics["precision"], metrics["recall"]
    metrics["f1"] = round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0

    # Interpretación en español
    metrics["interpretacion"] = _interpretar(metrics)

    return metrics


def _interpretar(m: dict) -> dict:
    def nivel(valor: float, bueno: float, excelente: float) -> str:
        if valor >= excelente:
            return "excelente"
        if valor >= bueno:
            return "bueno"
        if valor >= bueno * 0.7:
            return "aceptable"
        return "mejorable"

    return {
        "precision": (
            f"{m['precision']:.1%} — "
            f"{nivel(m['precision'], 0.75, 0.90)} "
            "(proporción de detecciones correctas)"
        ),
        "recall": (
            f"{m['recall']:.1%} — "
            f"{nivel(m['recall'], 0.70, 0.85)} "
            "(proporción de personas realmente detectadas)"
        ),
        "map50": (
            f"{m['map50']:.1%} — "
            f"{nivel(m['map50'], 0.70, 0.85)} "
            "(precisión media con IoU 50%)"
        ),
        "map50_95": (
            f"{m['map50_95']:.1%} — "
            f"{nivel(m['map50_95'], 0.50, 0.65)} "
            "(precisión media estricta IoU 50-95%)"
        ),
        "f1": f"{m['f1']:.1%} — equilibrio precision/recall",
    }


def imprimir_reporte(metrics: dict) -> None:
    print(f"\n{'─' * 55}")
    print("  RESULTADOS")
    print(f"{'─' * 55}")
    print(f"  mAP@0.5      : {metrics['map50']:.1%}")
    print(f"  mAP@0.5:0.95 : {metrics['map50_95']:.1%}")
    print(f"  Precision    : {metrics['precision']:.1%}")
    print(f"  Recall       : {metrics['recall']:.1%}")
    print(f"  F1-Score     : {metrics['f1']:.1%}")
    print(f"\n  Interpretación:")
    for clave, texto in metrics["interpretacion"].items():
        print(f"    • {clave}: {texto}")
    print(f"{'─' * 55}\n")


def guardar_reporte(metrics: dict) -> Path:
    cfg.REPORTE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = cfg.REPORTE_DIR / f"eval_precision_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"📁 Reporte guardado: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="Evaluar precisión del detector de personas")
    parser.add_argument("--dataset", default=None, help="coco8.yaml (rápido) o coco.yaml (completo)")
    parser.add_argument("--split", default=None, help="val o test")
    args = parser.parse_args()

    metrics = evaluar(args.dataset, args.split)
    imprimir_reporte(metrics)
    guardar_reporte(metrics)


if __name__ == "__main__":
    main()
