"""Envío de alertas con imagen por WhatsApp (Green API o Meta Cloud API)."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

WHATSAPP_DESTINO = os.getenv("WHATSAPP_DESTINO", "51940893552")
GREEN_API_INSTANCE = os.getenv("GREEN_API_INSTANCE", "").strip()
GREEN_API_TOKEN = os.getenv("GREEN_API_TOKEN", "").strip()
GREEN_API_URL = os.getenv("GREEN_API_URL", "https://api.green-api.com").strip().rstrip("/")
META_TOKEN = os.getenv("WHATSAPP_TOKEN", "").strip()
META_PHONE_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "").strip()


def _solo_digitos(numero: str) -> str:
    return "".join(c for c in numero if c.isdigit())


def _chat_id_green(numero: str) -> str:
    return f"{_solo_digitos(numero)}@c.us"


def _enviar_green_api(imagen_path: str, caption: str) -> bool:
    if not GREEN_API_INSTANCE or not GREEN_API_TOKEN:
        return False
    url = f"{GREEN_API_URL}/waInstance{GREEN_API_INSTANCE}/sendFileByUpload/{GREEN_API_TOKEN}"
    try:
        with open(imagen_path, "rb") as img:
            r = requests.post(
                url,
                data={"chatId": _chat_id_green(WHATSAPP_DESTINO), "caption": caption},
                files={"file": ("deteccion.jpg", img, "image/jpeg")},
                timeout=30,
            )
        if r.status_code == 200 and r.json().get("idMessage"):
            print(f"[OK] WhatsApp (Green API) -> +{_solo_digitos(WHATSAPP_DESTINO)}")
            return True
        if r.status_code == 401:
            print(
                "[ERR] Green API 401: idInstance o apiToken incorrectos. "
                f"Revisa GREEN_API_INSTANCE ({GREEN_API_INSTANCE}) y GREEN_API_TOKEN en .env "
                "contra el panel de green-api.com"
            )
        else:
            print(f"[ERR] Green API {r.status_code}: {r.text[:300]}")
    except Exception as e:
        print(f"[ERR] Green API error: {e}")
    return False


def _meta_subir_media(imagen_path: str) -> str | None:
    url = f"https://graph.facebook.com/v21.0/{META_PHONE_ID}/media"
    try:
        with open(imagen_path, "rb") as f:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {META_TOKEN}"},
                data={"messaging_product": "whatsapp", "type": "image/jpeg"},
                files={"file": f},
                timeout=30,
            )
        if r.status_code == 200:
            return r.json().get("id")
        print(f"[ERR] Meta upload {r.status_code}: {r.text[:300]}")
    except Exception as e:
        print(f"[ERR] Meta upload error: {e}")
    return None


def _enviar_meta_cloud(imagen_path: str, caption: str) -> bool:
    if not META_TOKEN or not META_PHONE_ID:
        return False
    media_id = _meta_subir_media(imagen_path)
    if not media_id:
        return False
    destino = _solo_digitos(WHATSAPP_DESTINO)
    url = f"https://graph.facebook.com/v21.0/{META_PHONE_ID}/messages"
    payload = {
        "messaging_product": "whatsapp",
        "to": destino,
        "type": "image",
        "image": {"id": media_id, "caption": caption[:1024]},
    }
    try:
        r = requests.post(
            url,
            headers={"Authorization": f"Bearer {META_TOKEN}", "Content-Type": "application/json"},
            json=payload,
            timeout=30,
        )
        if r.status_code == 200:
            print(f"[OK] WhatsApp (Meta API) -> +{destino}")
            return True
        print(f"[ERR] Meta send {r.status_code}: {r.text[:300]}")
    except Exception as e:
        print(f"[ERR] Meta send error: {e}")
    return False


def whatsapp_configurado() -> bool:
    return bool(
        (GREEN_API_INSTANCE and GREEN_API_TOKEN)
        or (META_TOKEN and META_PHONE_ID)
    )


def enviar_alerta_pasadizo(reporte: str, frame_bgr) -> bool:
    """Envía captura completa del pasadizo + reporte al regente (WHATSAPP_DESTINO)."""
    if not whatsapp_configurado():
        print("[AVISO] WhatsApp no configurado.")
        return False

    caption = reporte[:1024]
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=ROOT)
    tmp_path = tmp.name
    tmp.close()
    try:
        ok_img = cv2.imwrite(tmp_path, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok_img:
            print("[ERR] No se pudo guardar imagen para WhatsApp")
            return False
        if _enviar_green_api(tmp_path, caption):
            return True
        return _enviar_meta_cloud(tmp_path, caption)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def enviar_alerta_whatsapp(
    residente_id: str,
    nombre_completo: str,
    frame_bgr,
    confianza: float | None = None,
) -> bool:
    """Envía foto + texto al número configurado en WHATSAPP_DESTINO."""
    if not whatsapp_configurado():
        print("[AVISO] WhatsApp no configurado. Anade GREEN_API_* o WHATSAPP_TOKEN en .env")
        return False

    conf_txt = f"{confianza:.0%}" if confianza is not None else "N/A"
    ahora = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    caption = (
        f"*Residente detectado*\n\n"
        f"*Nombre:* {nombre_completo}\n"
        f"*ID:* {residente_id}\n"
        f"*Confianza:* {conf_txt}\n"
        f"*Hora:* {ahora}\n"
        f"Sistema de vigilancia residencial"
    )

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=ROOT)
    tmp_path = tmp.name
    tmp.close()
    try:
        ok_img = cv2.imwrite(tmp_path, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok_img:
            print("[ERR] No se pudo guardar imagen para WhatsApp")
            return False
        if _enviar_green_api(tmp_path, caption):
            return True
        return _enviar_meta_cloud(tmp_path, caption)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
