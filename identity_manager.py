"""
Re-identificación de personas: ID único persistente por rostro (ArcFace).
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

import config_loader as cfg

_PARENT = Path(__file__).resolve().parent.parent
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))
from face_embedder import FaceEmbedder


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


@dataclass
class PersonIdentity:
    identity_id: str
    embedding: list[float]
    primera_vez: str
    ultima_vez: str
    alerta_enviada: bool = False
    apariciones: int = 1
    embeddings: list[list[float]] = field(default_factory=list)


class IdentityManager:
    def __init__(self):
        self._embedder = FaceEmbedder(
            model_name=cfg.FACE_MODEL,
            det_thresh=cfg.FACE_DET_THRESH,
            min_det_score=cfg.FACE_MIN_DET_SCORE,
            min_face_size=cfg.FACE_MIN_SIZE,
            models_root=cfg.FACE_MODELS_ROOT,
        )
        self._identities: dict[str, PersonIdentity] = {}
        self._track_to_identity: dict[int, str] = {}
        self._counter = 0
        self._alertadas: set[str] = set()
        self._archivo = cfg.REID_ARCHIVO
        if cfg.REID_PERSISTIR and self._archivo.exists():
            self._cargar()

    def _cargar(self) -> None:
        try:
            with open(self._archivo, encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("identidades", data.get("personas", [])):
                if "embeddings" not in item or not item["embeddings"]:
                    item["embeddings"] = [item["embedding"]]
                ident = PersonIdentity(**{k: v for k, v in item.items() if k in PersonIdentity.__dataclass_fields__})
                self._identities[ident.identity_id] = ident
                if ident.alerta_enviada:
                    self._alertadas.add(ident.identity_id)
                num = int(ident.identity_id.split("-")[-1])
                self._counter = max(self._counter, num)
        except (json.JSONDecodeError, OSError, ValueError, TypeError) as e:
            print(f"[AVISO] No se pudieron cargar identidades guardadas: {e}")

    def guardar(self) -> None:
        if not cfg.REID_PERSISTIR:
            return
        self._archivo.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "actualizado": datetime.now().isoformat(timespec="seconds"),
            "motor": f"insightface/{cfg.FACE_MODEL}",
            "identidades": [asdict(p) for p in self._identities.values()],
        }
        with open(self._archivo, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def _nuevo_id(self) -> str:
        self._counter += 1
        return f"P-{self._counter:04d}"

    @staticmethod
    def _galeria(ident: PersonIdentity) -> list[np.ndarray]:
        fuente = ident.embeddings if ident.embeddings else [ident.embedding]
        return [np.array(e, dtype=np.float32) for e in fuente]

    def _mejor_similitud(self, embedding: np.ndarray) -> tuple[str | None, float]:
        mejor_id = None
        mejor_sim = -1.0
        for ident in self._identities.values():
            for ref in self._galeria(ident):
                sim = _cosine_similarity(embedding, ref)
                if sim > mejor_sim:
                    mejor_sim = sim
                    mejor_id = ident.identity_id
        if mejor_id and mejor_sim >= cfg.REID_UMBRAL:
            return mejor_id, mejor_sim
        return None, mejor_sim

    def _buscar_coincidencia(self, embedding: np.ndarray) -> tuple[str | None, float]:
        mejor_id, mejor_sim = self._mejor_similitud(embedding)
        if not mejor_id:
            return None, mejor_sim

        segundos: list[float] = []
        for ident in self._identities.values():
            if ident.identity_id == mejor_id:
                continue
            for ref in self._galeria(ident):
                segundos.append(_cosine_similarity(embedding, ref))
        segundo = max(segundos) if segundos else 0.0
        if (mejor_sim - segundo) < cfg.REID_MARGEN:
            return None, mejor_sim
        return mejor_id, mejor_sim

    def _agregar_a_galeria(self, identity_id: str, embedding: np.ndarray) -> None:
        ident = self._identities[identity_id]
        galeria = self._galeria(ident)
        if any(_cosine_similarity(embedding, ref) > 0.92 for ref in galeria):
            return
        ident.embeddings = [e.tolist() for e in galeria]
        ident.embeddings.append(embedding.tolist())
        if len(ident.embeddings) > cfg.REID_MAX_EMBEDDINGS:
            ident.embeddings = ident.embeddings[-cfg.REID_MAX_EMBEDDINGS :]
        ident.embedding = ident.embeddings[0]

    def _actualizar_embedding(self, identity_id: str, embedding: np.ndarray) -> None:
        ident = self._identities[identity_id]
        ref = np.array(ident.embedding, dtype=np.float32)
        mezcla = 0.85 * ref + 0.15 * embedding
        mezcla /= np.linalg.norm(mezcla)
        ident.embedding = mezcla.tolist()
        if ident.embeddings:
            ident.embeddings[0] = ident.embedding
        ident.ultima_vez = datetime.now().isoformat(timespec="seconds")
        ident.apariciones += 1
        self._agregar_a_galeria(identity_id, embedding)

    def get_identity_for_track(self, track_id: int) -> str | None:
        return self._track_to_identity.get(track_id)

    def actualizar_apariencia(
        self,
        frame: np.ndarray,
        track_id: int,
        bbox: tuple[float, float, float, float],
    ) -> None:
        identity_id = self._track_to_identity.get(track_id)
        if not identity_id:
            return
        embedding = self._embedder.extract(frame, bbox)
        if embedding is not None:
            self._actualizar_embedding(identity_id, embedding)

    def resolver(
        self,
        frame: np.ndarray,
        track_id: int,
        bbox: tuple[float, float, float, float],
    ) -> tuple[str | None, bool, float]:
        if track_id in self._track_to_identity:
            identity_id = self._track_to_identity[track_id]
            embedding = self._embedder.extract(frame, bbox)
            if embedding is not None:
                self._actualizar_embedding(identity_id, embedding)
            return identity_id, False, 1.0

        embedding = self._embedder.extract(frame, bbox)
        if embedding is None:
            return None, False, 0.0

        match_id, sim = self._buscar_coincidencia(embedding)
        ahora = datetime.now().isoformat(timespec="seconds")

        if match_id:
            self._track_to_identity[track_id] = match_id
            self._actualizar_embedding(match_id, embedding)
            print(f"♻️  Persona reconocida: {match_id} (similitud {sim:.0%})")
            return match_id, False, sim

        identity_id = self._nuevo_id()
        self._identities[identity_id] = PersonIdentity(
            identity_id=identity_id,
            embedding=embedding.tolist(),
            embeddings=[embedding.tolist()],
            primera_vez=ahora,
            ultima_vez=ahora,
        )
        self._track_to_identity[track_id] = identity_id
        return identity_id, True, 0.0

    def debe_alertar(self, identity_id: str) -> bool:
        if identity_id in self._alertadas:
            return False
        self._alertadas.add(identity_id)
        if identity_id in self._identities:
            self._identities[identity_id].alerta_enviada = True
        return True

    def marcar_sin_alerta(self, identity_id: str) -> None:
        self._alertadas.discard(identity_id)

    @property
    def total_identidades(self) -> int:
        return len(self._identities)

    @property
    def identidades_conocidas(self) -> set[str]:
        return set(self._identities.keys())
