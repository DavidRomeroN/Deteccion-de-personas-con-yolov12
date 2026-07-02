"""Vigilancia nocturna del pasadizo: detecta cualquier persona y alerta al regente."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, time as dt_time
from pathlib import Path

import cv2
import numpy as np
import yaml
from tkinter import messagebox

ROOT = Path(__file__).resolve().parent
with open(ROOT / "config.yaml", encoding="utf-8") as _f:
    _CFG = yaml.safe_load(_f)

_P = _CFG.get("pasadizo", {})
HORA_INICIO = int(_P.get("hora_inicio", 22))
HORA_FIN = int(_P.get("hora_fin", 5))
PASADIZO_CONF = float(_P.get("conf_minima", 0.35))
PASADIZO_CONFIRMAR = int(_P.get("confirmar_frames", 4))
PASADIZO_COOLDOWN = int(_P.get("cooldown_seg", 90))
CLIP_PRE = float(_P.get("clip_segundos_previos", 3))
CLIP_POST = float(_P.get("clip_segundos_posteriores", 5))
CLIP_FPS = int(_P.get("clip_fps", 12))
FORZAR_HORARIO = bool(_P.get("forzar_horario", False))
ZONA_NOMBRE = _P.get("zona", "Pasadizo entre casas")
SUCESOS_DIR = ROOT / _P.get("directorio_sucesos", "sucesos")
CAMARA_CFG = _CFG.get("camara", 0)

COLOR_ALERTA = (0, 0, 255)
COLOR_VIGILANDO = (0, 200, 255)
COLOR_ESPERA = (120, 120, 120)


def en_horario_vigilancia() -> bool:
    """True entre hora_inicio y hora_fin (ej. 22:00 — 05:00, cruza medianoche)."""
    if FORZAR_HORARIO:
        return True
    ahora = datetime.now().time()
    ini = dt_time(HORA_INICIO, 0)
    fin = dt_time(HORA_FIN, 0)
    if HORA_INICIO > HORA_FIN:
        return ahora >= ini or ahora < fin
    return ini <= ahora < fin


def _texto_horario_activo() -> str:
    return f"{HORA_INICIO:02d}:00 — {HORA_FIN:02d}:00"


@dataclass
class DeteccionPasadizo:
    box: list[float]
    conf: float
    identidad: str
    residente_id: str
    score_id: float


class GrabadorClip:
    """Buffer circular + captura posterior para armar clip corto."""

    def __init__(self, pre_seg: float, post_seg: float, fps: int):
        self.fps = max(8, fps)
        self.pre_max = max(8, int(pre_seg * self.fps))
        self.post_max = max(8, int(post_seg * self.fps))
        self._pre: deque[np.ndarray] = deque(maxlen=self.pre_max)
        self._post: list[np.ndarray] = []
        self._capturando_post = False
        self._post_listo = False

    def tick(self, frame: np.ndarray) -> None:
        copia = frame.copy()
        self._pre.append(copia)
        if self._capturando_post and not self._post_listo:
            self._post.append(copia)
            if len(self._post) >= self.post_max:
                self._post_listo = True
                self._capturando_post = False

    def iniciar_post(self) -> None:
        self._post = []
        self._capturando_post = True
        self._post_listo = False

    def listo(self) -> bool:
        return self._post_listo

    def guardar(self, path: Path) -> bool:
        frames = list(self._pre) + self._post
        if len(frames) < 4:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(path), fourcc, self.fps, (w, h))
        if not out.isOpened():
            return False
        for f in frames:
            if f.shape[:2] != (h, w):
                f = cv2.resize(f, (w, h))
            out.write(f)
        out.release()
        return path.exists() and path.stat().st_size > 0


class VigilanciaPasadizo:
    def __init__(self, registro):
        from app import MotorRostro, MotorYOLO, _barra_inferior, _hud_barra, dibujar_marco

        self._dibujar_marco = dibujar_marco
        self._hud = _hud_barra
        self._barra = _barra_inferior
        self.yolo = MotorYOLO()
        self.rostro = MotorRostro()
        self.registro = registro
        self._reid = None
        self._esq = None
        self.grabador = GrabadorClip(CLIP_PRE, CLIP_POST, CLIP_FPS)
        self.historial_mod = None

        self._confirmando = 0
        self._ultimo_alerta = 0.0
        self._esperando_clip = False
        self._evento_pendiente: dict | None = None
        self._fps_ema = 0.0
        self._lock = threading.Lock()
        self._frame_n = 0
        self._ultimas_personas: list = []

    def _set_historial(self, historial):
        self.historial_mod = historial

    def _identificar_rapido(self, frame, box) -> tuple[str, str, float]:
        from app import MotorEsqueleto, MotorReID, ORI_CARA_A_CUERPO

        crop = self.yolo.crop(frame, box)
        fr, kps = self.rostro.en_bbox(frame, box)
        hay_rostro = fr is not None
        ori_cara = self.rostro.orientacion(kps) if hay_rostro and kps is not None else None

        if self._reid is None:
            self._reid = MotorReID()
        if self._esq is None:
            self._esq = MotorEsqueleto()
        fd = self._reid.extraer(crop)
        fe, ori_c = self._esq.analizar(crop, hay_rostro=hay_rostro)
        if ori_c is None and ori_cara:
            ori_c = ORI_CARA_A_CUERPO.get(ori_cara)

        persona, score, _ = self.registro.identificar_fusion(
            fr, fd, fe,
            ori_cuerpo=ori_c,
            hay_rostro=hay_rostro,
            ori_cara=ori_cara,
        )
        if persona:
            return persona.nombre_completo, persona.id, score
        return "Persona no identificada", "", 0.0

    def _armar_reporte(
        self, detecciones: list[DeteccionPasadizo], en_horario: bool,
    ) -> str:
        lineas = [
            f"ALERTA PASADIZO — {ZONA_NOMBRE}",
            f"Fecha: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}",
            f"Horario vigilancia: {_texto_horario_activo()}",
            f"Estado: {'EN HORARIO' if en_horario else 'FUERA DE HORARIO (solo registro)'}",
            f"Personas detectadas: {len(detecciones)}",
            "",
        ]
        for i, d in enumerate(detecciones, 1):
            lineas.append(f"Persona {i}: {d.identidad}")
            if d.residente_id:
                lineas.append(f"  ID residente: {d.residente_id}")
            lineas.append(f"  Confianza detección: {d.conf:.0%}")
            if d.score_id > 0:
                lineas.append(f"  Similitud identidad: {d.score_id:.0%}")
        lineas.append("")
        lineas.append("Sistema de vigilancia residencial")
        return "\n".join(lineas)

    def _procesar_alerta(self, frame_anotado: np.ndarray, detecciones: list[DeteccionPasadizo]) -> None:
        from historial_sucesos import HistorialSucesos
        from whatsapp_utils import enviar_alerta_pasadizo, whatsapp_configurado

        if self.historial_mod is None:
            self.historial_mod = HistorialSucesos(SUCESOS_DIR)

        en_horario = en_horario_vigilancia()
        principal = detecciones[0]
        reporte = self._armar_reporte(detecciones, en_horario)

        tmp_dir = SUCESOS_DIR / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_tmp = tmp_dir / f"captura_{ts}.jpg"
        vid_tmp = tmp_dir / f"clip_{ts}.mp4"

        cv2.imwrite(str(img_tmp), frame_anotado, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.grabador.guardar(vid_tmp)

        wa_ok = False
        if en_horario and whatsapp_configurado():
            wa_ok = enviar_alerta_pasadizo(reporte, frame_anotado)

        self.historial_mod.registrar(
            zona=ZONA_NOMBRE,
            reporte=reporte,
            identidad=principal.identidad,
            residente_id=principal.residente_id,
            personas=len(detecciones),
            confianza=principal.conf,
            imagen=img_tmp,
            video=vid_tmp if vid_tmp.exists() else None,
            whatsapp_enviado=wa_ok,
        )
        print(f"[PASADIZO] Suceso registrado — {principal.identidad} | WA={'si' if wa_ok else 'no'}")

    def _disparar_alerta(self, frame: np.ndarray, detecciones: list[DeteccionPasadizo]) -> None:
        self.grabador.iniciar_post()
        self._esperando_clip = True
        self._evento_pendiente = {
            "frame": frame.copy(),
            "detecciones": detecciones,
        }
        self._ultimo_alerta = time.time()

    def procesar(self, frame: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        self.grabador.tick(frame)
        self._frame_n += 1

        if self._esperando_clip and self.grabador.listo() and self._evento_pendiente:
            payload = self._evento_pendiente
            self._evento_pendiente = None
            self._esperando_clip = False
            threading.Thread(
                target=self._procesar_alerta,
                args=(payload["frame"], payload["detecciones"]),
                daemon=True,
            ).start()

        from app import YOLO_CADA_N

        if self._frame_n % YOLO_CADA_N == 0 or not self._ultimas_personas:
            self._ultimas_personas = self.yolo.detectar_todas(frame)
        personas = self._ultimas_personas

        out = frame
        en_horario = en_horario_vigilancia()
        cajas: list[tuple[list[float], float]] = []

        for box, conf in personas:
            if conf < PASADIZO_CONF:
                continue
            cajas.append((box, conf))
            x1, y1, x2, y2 = map(int, box)
            self._dibujar_marco(out, x1, y1, x2, y2, f"Persona {conf:.0%}", COLOR_ALERTA, rapido=True)

        hay_persona = len(cajas) > 0
        ahora = time.time()

        if hay_persona:
            self._confirmando += 1
        else:
            self._confirmando = max(0, self._confirmando - 1)

        puede_alertar = (
            hay_persona
            and self._confirmando >= PASADIZO_CONFIRMAR
            and not self._esperando_clip
            and (ahora - self._ultimo_alerta) >= PASADIZO_COOLDOWN
        )

        if puede_alertar and en_horario:
            detecciones: list[DeteccionPasadizo] = []
            for box, conf in cajas:
                identidad, rid, score = self._identificar_rapido(out, box)
                detecciones.append(DeteccionPasadizo(
                    box=box, conf=conf,
                    identidad=identidad, residente_id=rid, score_id=score,
                ))
            for det in detecciones:
                x1, y1, x2, y2 = map(int, det.box)
                self._dibujar_marco(
                    out, x1, y1, x2, y2,
                    f"{det.identidad} {det.conf:.0%}", COLOR_ALERTA, rapido=True,
                )
            self._disparar_alerta(out, detecciones)
        elif puede_alertar and not en_horario:
            self._ultimo_alerta = ahora
            self._confirmando = 0

        ms = (time.perf_counter() - t0) * 1000
        fps = 1000.0 / ms if ms > 0 else 0
        self._fps_ema = fps if self._fps_ema == 0 else 0.85 * self._fps_ema + 0.15 * fps

        estado = "VIGILANCIA ACTIVA" if en_horario else "ESPERA (fuera de horario)"
        color_est = COLOR_VIGILANDO if en_horario else COLOR_ESPERA
        self._hud(
            out,
            f"PASADIZO — {estado}",
            f"FPS {self._fps_ema:.0f}  |  Personas {len(cajas)}  |  "
            f"Horario {_texto_horario_activo()}  |  Confirm {self._confirmando}/{PASADIZO_CONFIRMAR}",
        )
        if not en_horario:
            cv2.putText(
                out, "Fuera de horario: detecta pero no alerta por WhatsApp",
                (12, 72), cv2.FONT_HERSHEY_DUPLEX, 0.42, color_est, 1, cv2.LINE_AA,
            )
        self._barra(out, "Q = salir   Vigilancia pasadizo nocturna")
        return out


def modo_vigilancia_pasadizo(registro=None):
    from app import CAMARA, Registro, abrir_camara, leer_frame
    from historial_sucesos import HistorialSucesos
    from whatsapp_utils import whatsapp_configurado

    if registro is None:
        registro = Registro()

    if not whatsapp_configurado():
        print("[AVISO] WhatsApp no configurado — se guardará historial local sin enviar al regente.")

    vig = VigilanciaPasadizo(registro)
    vig._set_historial(HistorialSucesos(SUCESOS_DIR))

    cap = abrir_camara(CAMARA)
    if not cap.isOpened():
        messagebox.showerror("Error", f"No se abrió la cámara: {CAMARA}")
        return

    ventana = "Vigilancia Pasadizo"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ventana, 1000, 600)
    print(f"\nVigilancia pasadizo | Horario {_texto_horario_activo()} | Q=salir\n")

    try:
        while True:
            ret, frame = leer_frame(cap, 2)
            if not ret or frame is None:
                break
            frame = vig.procesar(frame)
            cv2.imshow(ventana, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
