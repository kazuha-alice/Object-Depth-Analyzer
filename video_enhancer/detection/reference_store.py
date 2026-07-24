from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from video_enhancer.detection.schemas import (
    ReferenceSet,
    ReferenceView,
    RegisteredObject,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReferenceStore:
    """Persistent metadata, images, embeddings, and in-memory embedding cache."""

    def __init__(self, root: str | Path, maximum_references: int = 12) -> None:
        self._root = Path(root)
        self._maximum_references = max(1, maximum_references)
        self._manifest_path = self._root / "references.json"
        self._lock = threading.RLock()
        self._objects: dict[str, RegisteredObject] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._root.mkdir(parents=True, exist_ok=True)
        self._load()

    @property
    def maximum_references(self) -> int:
        return self._maximum_references

    def _resolve_stored_path(self, relative: str) -> Path:
        path = (self._root / relative).resolve()
        root = self._root.resolve()
        if path != root and root not in path.parents:
            raise ValueError("Reference path escapes the configured store")
        return path

    def _load(self) -> None:
        if not self._manifest_path.is_file():
            return
        try:
            payload = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            for item in payload.get("objects", []):
                registered = RegisteredObject.from_dict(item)
                valid_references: list[ReferenceView] = []
                for reference in registered.references:
                    embedding_path = self._resolve_stored_path(reference.embedding_path)
                    image_path = self._resolve_stored_path(reference.image_path)
                    if not embedding_path.is_file() or not image_path.is_file():
                        continue
                    embedding = np.load(embedding_path, allow_pickle=False)
                    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
                    norm = float(np.linalg.norm(embedding))
                    if norm <= 0.0:
                        continue
                    self._embeddings[reference.reference_id] = embedding / norm
                    valid_references.append(reference)
                self._objects[registered.object_id] = replace(
                    registered,
                    references=tuple(valid_references),
                )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load reference manifest {self._manifest_path}"
            ) from exc

    def _save_manifest(self) -> None:
        payload = {
            "version": 1,
            "objects": [
                item.to_dict()
                for item in sorted(
                    self._objects.values(),
                    key=lambda value: value.created_at,
                )
            ],
        }
        temporary = self._manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self._manifest_path)

    def list_objects(self) -> list[dict]:
        with self._lock:
            return [
                item.to_dict()
                for item in sorted(
                    self._objects.values(),
                    key=lambda value: value.created_at,
                )
            ]

    def get_object(self, object_id: str) -> RegisteredObject:
        with self._lock:
            try:
                return self._objects[object_id]
            except KeyError as exc:
                raise KeyError(f"Unknown registered object: {object_id}") from exc

    def reference_set(self, object_id: str) -> ReferenceSet:
        with self._lock:
            registered = self.get_object(object_id)
            embeddings = [
                self._embeddings[reference.reference_id]
                for reference in registered.references
                if reference.reference_id in self._embeddings
            ]
            matrix = (
                np.stack(embeddings).astype(np.float32, copy=False)
                if embeddings
                else np.empty((0, 0), dtype=np.float32)
            )
            return ReferenceSet(registered, matrix)

    def add_reference(
        self,
        *,
        name: str,
        view: str,
        image_bgr: np.ndarray,
        embedding: np.ndarray,
        quality_score: float,
        duplicate_similarity: float,
        object_id: str | None = None,
        complete: bool = False,
    ) -> RegisteredObject:
        clean_name = name.strip()
        clean_view = view.strip().lower()
        if not clean_view or len(clean_view) > 40:
            raise ValueError("Reference view must contain 1–40 characters")

        normalized = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(normalized))
        if norm <= 0.0:
            raise ValueError("Reference embedding is empty")
        normalized /= norm

        with self._lock:
            if object_id is None:
                if not clean_name or len(clean_name) > 80:
                    raise ValueError("Object name must contain 1–80 characters")
                object_id = uuid.uuid4().hex
                registered = RegisteredObject(
                    object_id=object_id,
                    name=clean_name,
                    created_at=_utc_now(),
                    completed=False,
                    references=(),
                )
            else:
                registered = self.get_object(object_id)
                clean_name = registered.name

            if len(registered.references) >= self._maximum_references:
                raise ValueError(
                    f"An object can contain at most {self._maximum_references} references"
                )

            existing_embeddings = [
                self._embeddings[item.reference_id]
                for item in registered.references
                if item.reference_id in self._embeddings
            ]
            if existing_embeddings:
                most_similar = float(np.max(np.stack(existing_embeddings) @ normalized))
                if most_similar >= duplicate_similarity:
                    raise ValueError(
                        "This view is too similar to an existing reference; "
                        "rotate or reposition the object"
                    )

            reference_id = uuid.uuid4().hex
            image_relative = Path("images") / object_id / f"{reference_id}.jpg"
            embedding_relative = (
                Path("embeddings") / object_id / f"{reference_id}.npy"
            )
            image_path = self._resolve_stored_path(str(image_relative))
            embedding_path = self._resolve_stored_path(str(embedding_relative))
            image_path.parent.mkdir(parents=True, exist_ok=True)
            embedding_path.parent.mkdir(parents=True, exist_ok=True)

            ok, encoded = cv2.imencode(
                ".jpg",
                image_bgr,
                [cv2.IMWRITE_JPEG_QUALITY, 94],
            )
            if not ok:
                raise RuntimeError("Could not encode the reference image")
            image_temporary = image_path.with_suffix(".jpg.tmp")
            image_temporary.write_bytes(encoded.tobytes())
            os.replace(image_temporary, image_path)

            embedding_temporary = embedding_path.with_suffix(".npy.tmp")
            with embedding_temporary.open("wb") as handle:
                np.save(handle, normalized, allow_pickle=False)
            os.replace(embedding_temporary, embedding_path)

            reference = ReferenceView(
                reference_id=reference_id,
                view=clean_view,
                image_path=image_relative.as_posix(),
                embedding_path=embedding_relative.as_posix(),
                created_at=_utc_now(),
                quality_score=float(quality_score),
            )
            updated = replace(
                registered,
                name=clean_name,
                completed=bool(complete),
                references=registered.references + (reference,),
            )
            self._objects[object_id] = updated
            self._embeddings[reference_id] = normalized
            self._save_manifest()
            return updated

    def complete(self, object_id: str) -> RegisteredObject:
        with self._lock:
            registered = self.get_object(object_id)
            if not registered.references:
                raise ValueError("Registration needs at least one reference image")
            updated = replace(registered, completed=True)
            self._objects[object_id] = updated
            self._save_manifest()
            return updated

    def delete(self, object_id: str) -> None:
        with self._lock:
            registered = self.get_object(object_id)
            for reference in registered.references:
                self._embeddings.pop(reference.reference_id, None)
            self._objects.pop(object_id)
            for directory in ("images", "embeddings"):
                target = self._resolve_stored_path(str(Path(directory) / object_id))
                if target.is_dir():
                    shutil.rmtree(target)
            self._save_manifest()
