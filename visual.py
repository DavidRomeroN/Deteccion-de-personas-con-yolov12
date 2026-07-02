"""Dibujo en tiempo real: cajas visibles, ID grande y lista de personas."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from detector import DeteccionPersona

# BGR
COLOR_DETECTANDO = (0, 120, 255)
COLOR_NUEVA = (0, 255, 80)
COLOR_CONOCIDA = (255, 200, 0)
COLOR_BAJA = (0, 220, 255)


def _escala_texto(altura_bbox: int) -> float:
    return float(np.clip(altura_bbox / 280, 0.65, 1.35))


def _grosor_pulso(frame_idx: int, base: int = 3) -> int:
    return base + int(2 * abs(math.sin(frame_idx * 0.12)))


def _estado_visual(det: DeteccionPersona, frames_ok: int, frames_necesarios: int) -> str:
    if det.identity_id:
        return "conocida" if det.similitud_reid > 0 and not det.es_identidad_nueva else "identificado"
    if frames_ok > 0:
        return "detectando"
    return "persona"


def _color_estado(estado: str) -> tuple[int, int, int]:
    return {
        "persona": COLOR_BAJA,
        "detectando": COLOR_DETECTANDO,
        "identificado": COLOR_NUEVA,
        "conocida": COLOR_CONOCIDA,
    }.get(estado, COLOR_BAJA)


def _dibujar_esquinas(frame, x1, y1, x2, y2, color, grosor, largo=None):
    if largo is None:
        largo = max(18, int((x2 - x1) * 0.12))
    pts = [
        ((x1, y1), (x1 + largo, y1), (x1, y1 + largo)),
        ((x2, y1), (x2 - largo, y1), (x2, y1 + largo)),
        ((x1, y2), (x1 + largo, y2), (x1, y2 - largo)),
        ((x2, y2), (x2 - largo, y2), (x2, y2 - largo)),
    ]
    for a, b, c in pts:
        cv2.line(frame, a, b, color, grosor, cv2.LINE_AA)
        cv2.line(frame, a, c, color, grosor, cv2.LINE_AA)


def _fondo_texto(frame, x, y, texto, escala, grosor, color_fondo, color_texto):
    (tw, th), baseline = cv2.getTextSize(
        texto, cv2.FONT_HERSHEY_DUPLEX, escala, grosor
    )
    pad = 8
    cv2.rectangle(
        frame,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad // 2),
        color_fondo,
        -1,
    )
    cv2.rectangle(
        frame,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad // 2),
        color_texto,
        2,
    )
    cv2.putText(
        frame,
        texto,
        (x, y),
        cv2.FONT_HERSHEY_DUPLEX,
        escala,
        color_texto,
        grosor,
        cv2.LINE_AA,
    )
    return tw, th


def dibujar_persona(
    frame,
    det: DeteccionPersona,
    *,
    frame_idx: int,
    frames_confirmados: int,
    frames_necesarios: int,
    es_nuevo_flash: bool = False,
) -> None:
    x1, y1, x2, y2 = (int(v) for v in det.bbox)
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return

    estado = _estado_visual(det, frames_confirmados, frames_necesarios)
    color = _color_estado(estado)
    grosor = _grosor_pulso(frame_idx, 4 if estado == "detectando" else 3)
    escala = _escala_texto(y2 - y1)

    # Relleno semitransparente
    overlay = frame.copy()
    tint = color if not es_nuevo_flash else (0, 255, 255)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), tint, -1)
    alpha = 0.22 if es_nuevo_flash else 0.12
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
    _dibujar_esquinas(frame, x1, y1, x2, y2, color, grosor + 1)

    # Etiqueta principal — ID grande y legible
    if det.identity_id:
        linea1 = "PERSONA"
        linea2 = det.identity_id
        linea3 = f"{det.confianza:.0%}"
        if estado == "conocida":
            linea1 = "RECONOCIDA"
    elif frames_confirmados > 0:
        linea1 = "DETECTANDO"
        linea2 = f"... {frames_confirmados}/{frames_necesarios}"
        linea3 = f"{det.confianza:.0%}"
    else:
        linea1 = "PERSONA"
        linea2 = "analizando..."
        linea3 = f"{det.confianza:.0%}"

    ty = max(50, y1 - 10)
    _fondo_texto(frame, x1, ty, linea1, escala * 0.55, 2, (20, 20, 20), color)
    _fondo_texto(
        frame,
        x1,
        ty + int(32 * escala),
        linea2,
        escala * 1.05,
        2,
        (10, 10, 10),
        (255, 255, 255),
    )
    _fondo_texto(
        frame,
        x1,
        ty + int(68 * escala),
        linea3,
        escala * 0.5,
        1,
        (30, 30, 30),
        color,
    )

    # Badge ID flotante en el centro superior del cuerpo
    if det.identity_id:
        cx = (x1 + x2) // 2
        badge = det.identity_id
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_DUPLEX, escala * 1.2, 3)
        bx1 = cx - bw // 2 - 14
        by1 = y1 + int((y2 - y1) * 0.08)
        cv2.rectangle(
            frame,
            (bx1, by1),
            (bx1 + bw + 28, by1 + bh + 20),
            color,
            -1,
        )
        cv2.putText(
            frame,
            badge,
            (bx1 + 14, by1 + bh + 8),
            cv2.FONT_HERSHEY_DUPLEX,
            escala * 1.2,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )


def dibujar_lista_personas(
    frame,
    detecciones: list[DeteccionPersona],
    *,
    frame_idx: int,
) -> None:
    """Panel lateral con todas las personas visibles ahora mismo."""
    if not detecciones:
        return

    h, w = frame.shape[:2]
    lineas: list[tuple[str, tuple[int, int, int]]] = [("EN ESCENA AHORA", (0, 255, 200))]

    vistos: set[str] = set()
    for det in sorted(detecciones, key=lambda d: d.identity_id or "Z"):
        if det.identity_id:
            if det.identity_id in vistos:
                continue
            vistos.add(det.identity_id)
            color = COLOR_CONOCIDA if det.similitud_reid > 0 and not det.es_identidad_nueva else COLOR_NUEVA
            lineas.append((f"{det.identity_id}  {det.confianza:.0%}", color))
        else:
            lineas.append((f"... detectando  {det.confianza:.0%}", COLOR_DETECTANDO))

    alto = 16 + len(lineas) * 30
    x2 = w - 12
    x1 = x2 - 270
    y1 = 58
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y1 + alto), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y1 + alto), (0, 255, 200), 2)

    for i, (texto, color) in enumerate(lineas):
        grosor = 2 if i == 0 else 1
        escala = 0.55 if i == 0 else 0.62
        cv2.putText(
            frame,
            texto,
            (x1 + 10, y1 + 24 + i * 30),
            cv2.FONT_HERSHEY_DUPLEX,
            escala,
            color,
            grosor,
            cv2.LINE_AA,
        )

    # Indicador parpadeo "EN VIVO"
    if int(frame_idx / 15) % 2 == 0:
        cv2.circle(frame, (x2 - 18, y1 + 16), 7, (0, 0, 255), -1)
        cv2.putText(
            frame,
            "LIVE",
            (x2 - 62, y1 + 20),
            cv2.FONT_HERSHEY_DUPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )


def dibujar_hud_superior(
    frame,
    fps: float,
    en_escena: int,
    total_ids: int,
    *,
    titulo: str = "DETECTOR PERSONAS  |  Re-ID",
) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.line(frame, (0, 48), (w, 48), (0, 255, 200), 1)
    cv2.putText(
        frame, titulo, (12, 20),
        cv2.FONT_HERSHEY_DUPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA,
    )
    stats = f"FPS {fps:.0f}   En escena {en_escena}   IDs {total_ids}"
    cv2.putText(
        frame, stats, (12, 40),
        cv2.FONT_HERSHEY_DUPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA,
    )


def dibujar_barra_inferior(frame, texto: str = "Q = salir") -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 26), (w, h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(
        frame, texto, (12, h - 8),
        cv2.FONT_HERSHEY_DUPLEX, 0.38, (160, 160, 160), 1, cv2.LINE_AA,
    )


def dibujar_banner_nueva_persona(frame, identity_id: str, frame_idx: int) -> None:
    """Flash breve cuando se confirma una persona nueva."""
    h, w = frame.shape[:2]
    texto = f"NUEVA PERSONA: {identity_id}"
    escala = 1.0
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_DUPLEX, escala, 2)
    x = (w - tw) // 2
    y = 90
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 55), (w, 130), (0, 80, 0), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(
        frame,
        texto,
        (x, y),
        cv2.FONT_HERSHEY_DUPLEX,
        escala,
        (0, 255, 120),
        3,
        cv2.LINE_AA,
    )
