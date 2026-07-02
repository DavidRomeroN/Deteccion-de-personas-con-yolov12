# Sistema de vigilancia residencial con YOLO v12

Detección de personas en tiempo real, reconocimiento multimodal de residentes (rostro + cuerpo + pose) y alertas por WhatsApp. Incluye modo de vigilancia nocturna del pasadizo con grabación de clips.

**Video demostrativo:** [Google Drive — Uso del programa con YOLO 12](https://drive.google.com/drive/folders/1tFt-AkjPKSF0P7mY9eSVmKSiwy58b8gY?usp=drive_link)

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![YOLO](https://img.shields.io/badge/YOLO-v12-green.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-orange.svg)

## Características

- **Registro guiado** de residentes en 5 poses (frontal, perfiles, cuerpo frente/perfil)
- **Detección en vivo** con YOLO12s y reconocimiento ArcFace (InsightFace 512D)
- **Fusión multimodal:** rostro + ReID corporal (ResNet18) + esqueleto (MediaPipe)
- **Alertas WhatsApp** al detectar un residente (Green API o Meta Cloud API)
- **Vigilancia del pasadizo** (22:00–05:00): clip de video + historial local
- **Capturas locales** al confirmar una detección

## Requisitos

- Windows 10/11 (probado con webcam DirectShow)
- Python 3.11+
- Webcam o URL de cámara IP / DroidCam
- Cuenta [Green API](https://green-api.com) para WhatsApp (opcional)

## Instalación

```bash
git clone https://github.com/DavidRomeroN/Deteccion-de-personas-con-yolov12.git
cd Deteccion-de-personas-con-yolov12

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
copy .env.example .env       # Windows
# cp .env.example .env       # Linux/Mac
```

Edita `.env` con tu cámara y credenciales de WhatsApp.

### Primera ejecución (descarga modelos)

```bash
python setup.py
python app.py
```

- **YOLO12s** se descarga automáticamente (~19 MB) si no existe `yolo12s.pt`
- **InsightFace** (`buffalo_s`) se descarga al primer reconocimiento facial en `modelos_insightface/`
- **MediaPipe Pose** se descarga en `modelos/` al registrar o detectar con esqueleto

## Configuración

| Archivo | Descripción |
|---------|-------------|
| `.env` | Cámara, WhatsApp, tokens (no subir a Git) |
| `config.yaml` | Umbrales, horarios, modelo YOLO, parámetros InsightFace |

### WhatsApp (Green API)

1. Crea una instancia en [green-api.com](https://green-api.com)
2. Copia `idInstance` y `apiTokenInstance` a `.env`
3. `WHATSAPP_DESTINO` = número del regente con código de país (ej. `519XXXXXXXX`)

```env
GREEN_API_INSTANCE=1234567890
GREEN_API_TOKEN=tu_token
WHATSAPP_DESTINO=51999999999
ORIGEN_CAMARA=0
```

## Uso

```bash
python app.py
# o en Windows:
iniciar.bat
```

### Flujo recomendado

1. **Registrar residente** — completa los 5 pasos frente a la cámara
2. **Prender cámara — detectar residentes** — identificación en tiempo real
3. **Vigilancia pasadizo** — modo nocturno con video y alertas
4. **Historial de sucesos** — revisar clips y capturas guardadas

### Colores en pantalla

| Color | Significado |
|-------|-------------|
| Cian / amarillo | Residente identificado |
| Amarillo claro | Candidato en confirmación (`? Nombre 1/2`) |
| Rojo | Desconocido |

## Estructura del proyecto

```
.
├── app.py                  # Núcleo: registro, detección, UI
├── face_embedder.py        # InsightFace RetinaFace + ArcFace
├── vigilancia_pasadizo.py  # Modo nocturno del pasadizo
├── whatsapp_utils.py       # Envío de alertas
├── historial_sucesos.py    # Historial y clips
├── config.yaml             # Parámetros del sistema
├── requirements.txt
├── setup.py                # Preparación inicial
├── registrados/            # Base de residentes (gitignored)
├── capturas/               # Fotos de detecciones (gitignored)
└── sucesos/                # Clips del pasadizo (gitignored)
```

## Tecnologías

| Componente | Librería / modelo |
|------------|-------------------|
| Detección personas | Ultralytics YOLO v12 (`yolo12s.pt`) |
| Reconocimiento facial | InsightFace ArcFace 512D (`buffalo_s`) |
| ReID corporal | ResNet18 (torchvision) |
| Pose / esqueleto | MediaPipe Pose Landmarker |
| Visión / cámara | OpenCV |
| Interfaz | Tkinter + OpenCV windows |
| Alertas | Green API / Meta WhatsApp Cloud |

## Privacidad y datos

No subas a Git:

- `.env` (tokens y números de teléfono)
- `registrados/personas.json` (biometría de residentes)
- `capturas/`, `sucesos/`, `logs/`

Usa `registrados/personas.json.example` como plantilla vacía.

## Solución de problemas

| Problema | Solución |
|----------|----------|
| Cámara negra | Cambia `ORIGEN_CAMARA` en `.env` (0 o 1). Evita cámara virtual NVIDIA si da ruido |
| WhatsApp 401 | Revisa `GREEN_API_INSTANCE` y `GREEN_API_TOKEN` en el panel de Green API |
| No reconoce residentes | Re-registra completando los 5 pasos; buena iluminación |
| Lento en CPU | En `config.yaml` usa `face_model: buffalo_s` y sube `cada_n_frames_reconocer` |

## Licencia

Proyecto académico / uso educativo. Revisa las licencias de [Ultralytics](https://github.com/ultralytics/ultralytics), [InsightFace](https://github.com/deepinsight/insightface) y [MediaPipe](https://developers.google.com/mediapipe) antes de uso comercial.

## Autor

David Romero Nina — [GitHub](https://github.com/DavidRomeroN)
