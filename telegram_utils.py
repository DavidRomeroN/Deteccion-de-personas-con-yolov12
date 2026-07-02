"""Envío de alertas por Telegram."""

from __future__ import annotations

import os
from datetime import datetime

import requests

import config_loader as cfg


def enviar_alerta_telegram(
    identity_id: str,
    frame,
    confianza: float | None = None,
    es_nueva: bool = True,
) -> bool:
    if not cfg.TELEGRAM_TOKEN or not cfg.CHAT_ID:
        print("[AVISO] TELEGRAM_TOKEN o CHAT_ID no configurados en .env")
        return False

    foto_path = f"alerta_{identity_id}.jpg"

    import cv2

    cv2.imwrite(foto_path, frame)

    ahora = datetime.now().strftime("%H:%M:%S")
    conf_txt = f"{confianza:.0%}" if confianza is not None else "N/A"
    tipo = "Nueva persona" if es_nueva else "Persona reconocida (sin re-alerta)"
    mensaje = (
        f"🚨 *¡PERSONA DETECTADA!* 🚨\n\n"
        f"🆔 *ID único:* `{identity_id}`\n"
        f"🎯 *Confianza:* {conf_txt}\n"
        f"📋 *Estado:* {tipo}\n"
        f"🕒 *Hora:* {ahora}\n"
        f"📊 *Sistema:* monitoreo activo"
    )

    url = f"https://api.telegram.org/bot{cfg.TELEGRAM_TOKEN}/sendPhoto"
    try:
        with open(foto_path, "rb") as foto:
            response = requests.post(
                url,
                data={
                    "chat_id": cfg.CHAT_ID,
                    "caption": mensaje,
                    "parse_mode": "Markdown",
                },
                files={"photo": foto},
                timeout=15,
            )
        if response.status_code == 200:
            print(f"✅ Alerta enviada — {identity_id} (conf {conf_txt})")
            return True
        print(f"❌ Telegram error {response.status_code}: {response.text}")
        return False
    except Exception as e:
        print(f"❌ Error Telegram: {e}")
        return False
    finally:
        if os.path.exists(foto_path):
            os.remove(foto_path)
