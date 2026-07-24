from __future__ import annotations

import numpy as np

from video_enhancer.detection.schemas import (
    CandidateDetection,
    ReferenceSet,
    TargetMatch,
)


class SimilarityMatcher:
    def match(
        self,
        candidates: list[CandidateDetection],
        candidate_embeddings: np.ndarray,
        references: ReferenceSet,
        *,
        threshold: float,
    ) -> TargetMatch | None:
        if not candidates or candidate_embeddings.size == 0:
            return None
        if references.embeddings.size == 0:
            return None
        if len(candidates) != candidate_embeddings.shape[0]:
            raise ValueError("Candidate and embedding counts do not match")

        similarities = candidate_embeddings @ references.embeddings.T
        candidate_index, reference_index = np.unravel_index(
            int(np.argmax(similarities)),
            similarities.shape,
        )
        score = float(similarities[candidate_index, reference_index])
        if score < threshold:
            return None

        reference = references.registered_object.references[reference_index]
        return TargetMatch(
            object_id=references.registered_object.object_id,
            target_name=references.registered_object.name,
            candidate=candidates[candidate_index],
            similarity=score,
            reference_id=reference.reference_id,
            reference_view=reference.view,
        )
