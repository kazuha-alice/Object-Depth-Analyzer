from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class CandidateDetection:
    class_id: int
    class_name: str
    confidence: float
    xyxy: tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class ReferenceView:
    reference_id: str
    view: str
    image_path: str
    embedding_path: str
    created_at: str
    quality_score: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReferenceView":
        return cls(
            reference_id=str(data["reference_id"]),
            view=str(data["view"]),
            image_path=str(data["image_path"]),
            embedding_path=str(data["embedding_path"]),
            created_at=str(data["created_at"]),
            quality_score=float(data.get("quality_score", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RegisteredObject:
    object_id: str
    name: str
    created_at: str
    completed: bool
    references: tuple[ReferenceView, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegisteredObject":
        return cls(
            object_id=str(data["object_id"]),
            name=str(data["name"]),
            created_at=str(data["created_at"]),
            completed=bool(data.get("completed", False)),
            references=tuple(
                ReferenceView.from_dict(item)
                for item in data.get("references", [])
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "name": self.name,
            "created_at": self.created_at,
            "completed": self.completed,
            "references": [item.to_dict() for item in self.references],
        }


@dataclass(frozen=True, slots=True)
class ReferenceSet:
    registered_object: RegisteredObject
    embeddings: np.ndarray


@dataclass(frozen=True, slots=True)
class TargetMatch:
    object_id: str
    target_name: str
    candidate: CandidateDetection
    similarity: float
    reference_id: str
    reference_view: str
    track_id: int = 0
    tracking_only: bool = False
