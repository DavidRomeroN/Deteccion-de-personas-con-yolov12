"""Historial local de sucesos: capturas, clips y reportes del pasadizo."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk


@dataclass
class Suceso:
    id: str
    fecha: str
    hora: str
    timestamp: str
    zona: str
    reporte: str
    identidad: str
    residente_id: str
    personas: int
    confianza: float
    imagen: str
    video: str
    whatsapp_enviado: bool = False
    tipo: str = "persona_pasadizo"


class HistorialSucesos:
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.base_dir / "index.json"
        self._sucesos: list[Suceso] = []
        self._cargar()

    def _cargar(self) -> None:
        if not self.index_path.exists():
            self._guardar_index()
            return
        try:
            with open(self.index_path, encoding="utf-8") as f:
                data = json.load(f)
            self._sucesos = [Suceso(**s) for s in data.get("sucesos", [])]
        except (json.JSONDecodeError, OSError, TypeError) as e:
            print(f"[AVISO] Historial corrupto: {e}")
            self._sucesos = []

    def _guardar_index(self) -> None:
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(
                {"actualizado": datetime.now().isoformat(timespec="seconds"),
                 "sucesos": [asdict(s) for s in self._sucesos]},
                f, indent=2, ensure_ascii=False,
            )

    def _nuevo_id(self) -> str:
        return datetime.now().strftime("SUC-%Y%m%d-%H%M%S")

    def registrar(
        self,
        *,
        zona: str,
        reporte: str,
        identidad: str,
        residente_id: str,
        personas: int,
        confianza: float,
        imagen: Path,
        video: Path | None,
        whatsapp_enviado: bool,
    ) -> Suceso:
        import shutil

        ahora = datetime.now()
        sid = self._nuevo_id()
        carpeta = self.base_dir / sid
        carpeta.mkdir(parents=True, exist_ok=True)

        img_dest = carpeta / "captura.jpg"
        vid_dest = carpeta / "clip.mp4"

        if imagen.exists():
            shutil.copy2(imagen, img_dest)
        if video and video.exists():
            shutil.copy2(video, vid_dest)

        suceso = Suceso(
            id=sid,
            fecha=ahora.strftime("%Y-%m-%d"),
            hora=ahora.strftime("%H:%M:%S"),
            timestamp=ahora.isoformat(timespec="seconds"),
            zona=zona,
            reporte=reporte,
            identidad=identidad,
            residente_id=residente_id,
            personas=personas,
            confianza=confianza,
            imagen=str(img_dest.relative_to(self.base_dir.parent)),
            video=str(vid_dest.relative_to(self.base_dir.parent)) if vid_dest.exists() else "",
            whatsapp_enviado=whatsapp_enviado,
        )
        self._sucesos.insert(0, suceso)
        self._guardar_index()
        self._log_evento(suceso)
        return suceso

    def _log_evento(self, s: Suceso) -> None:
        logs_dir = self.base_dir.parent / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "eventos.json"
        entrada = {
            "hora": s.hora,
            "fecha": s.fecha,
            "tipo": "pasadizo",
            "mensaje": s.reporte[:120],
            "residente_id": s.residente_id,
            "confianza": s.confianza,
            "suceso_id": s.id,
        }
        try:
            if log_path.exists():
                with open(log_path, encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = {"eventos": []}
            data["eventos"].insert(0, entrada)
            data["eventos"] = data["eventos"][:500]
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def listar(self) -> list[Suceso]:
        return list(self._sucesos)

    def resolver_ruta(self, rel: str) -> Path:
        return self.base_dir.parent / rel


def _abrir_archivo(path: Path) -> None:
    if not path.exists():
        messagebox.showwarning("Archivo", f"No existe:\n{path}")
        return
    if sys.platform == "win32":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


class VentanaHistorial:
    def __init__(self, historial: HistorialSucesos, parent: tk.Tk | None = None):
        self.historial = historial
        self.win = tk.Toplevel(parent)
        self.win.title("Historial de sucesos — Pasadizo")
        self.win.geometry("720x480")
        self.win.configure(bg="#14171c")
        self._mapa_ids: dict[str, Suceso] = {}
        self._ui()
        self._refrescar()

    def _ui(self) -> None:
        top = ttk.Frame(self.win)
        top.pack(fill="x", padx=12, pady=10)
        ttk.Label(top, text="Sucesos registrados en el pasadizo", font=("Segoe UI", 12, "bold")).pack(side="left")
        ttk.Button(top, text="Actualizar", command=self._refrescar).pack(side="right")

        cols = ("fecha", "hora", "identidad", "personas", "wa")
        self.tree = ttk.Treeview(self.win, columns=cols, show="headings", height=14)
        self.tree.heading("fecha", text="Fecha")
        self.tree.heading("hora", text="Hora")
        self.tree.heading("identidad", text="Persona")
        self.tree.heading("personas", text="N")
        self.tree.heading("wa", text="WA")
        self.tree.column("fecha", width=90)
        self.tree.column("hora", width=70)
        self.tree.column("identidad", width=180)
        self.tree.column("personas", width=40)
        self.tree.column("wa", width=40)
        self.tree.pack(fill="both", expand=True, padx=12, pady=4)

        self.txt = tk.Text(self.win, height=6, bg="#1e232b", fg="#e8eaed", font=("Segoe UI", 9))
        self.txt.pack(fill="x", padx=12, pady=4)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        btns = ttk.Frame(self.win)
        btns.pack(fill="x", padx=12, pady=10)
        ttk.Button(btns, text="Ver captura", command=self._ver_imagen).pack(side="left", padx=4)
        ttk.Button(btns, text="Reproducir video", command=self._ver_video).pack(side="left", padx=4)

    def _refrescar(self) -> None:
        self.historial._cargar()
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._mapa_ids.clear()
        for s in self.historial.listar():
            iid = self.tree.insert("", "end", values=(
                s.fecha, s.hora, s.identidad[:28], s.personas,
                "SI" if s.whatsapp_enviado else "NO",
            ))
            self._mapa_ids[iid] = s

    def _suceso_sel(self) -> Suceso | None:
        sel = self.tree.selection()
        if not sel:
            return None
        return self._mapa_ids.get(sel[0])

    def _on_select(self, _evt=None) -> None:
        s = self._suceso_sel()
        self.txt.delete("1.0", tk.END)
        if s:
            self.txt.insert(tk.END, s.reporte)

    def _ver_imagen(self) -> None:
        s = self._suceso_sel()
        if not s:
            messagebox.showinfo("Historial", "Selecciona un suceso.")
            return
        _abrir_archivo(self.historial.resolve_ruta(s.imagen))

    def _ver_video(self) -> None:
        s = self._suceso_sel()
        if not s or not s.video:
            messagebox.showinfo("Historial", "Este suceso no tiene video.")
            return
        _abrir_archivo(self.historial.resolve_ruta(s.video))
