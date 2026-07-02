"""Prepara carpetas y el modelo YOLO por defecto antes del primer uso."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent


def preparar() -> None:
    for carpeta in (
        "registrados",
        "capturas",
        "sucesos",
        "logs",
        "modelos",
        "modelos_insightface",
    ):
        (ROOT / carpeta).mkdir(parents=True, exist_ok=True)

    personas = ROOT / "registrados" / "personas.json"
    ejemplo = ROOT / "registrados" / "personas.json.example"
    if not personas.exists() and ejemplo.exists():
        personas.write_text(ejemplo.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[OK] Creado {personas.name} desde plantilla vacia")

    modelo = ROOT / "yolo12s.pt"
    if not modelo.exists():
        print("[INFO] Descargando yolo12s.pt (primera vez)...")
        from ultralytics import YOLO

        YOLO("yolo12s.pt")
        print("[OK] Modelo YOLO listo")
    else:
        print("[OK] yolo12s.pt ya existe")

    print("[OK] Entorno listo. Ejecuta: python app.py")


if __name__ == "__main__":
    preparar()
