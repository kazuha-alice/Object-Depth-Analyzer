from pathlib import Path
import shutil

import numpy as np
import pytest

from video_enhancer.detection.reference_store import ReferenceStore


def _reference_image() -> np.ndarray:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[::2, ::2] = 255
    image[1::2, 1::2] = 255
    return image


@pytest.fixture
def reference_root(request):
    root = Path("tests/reference_store_sandbox") / request.node.name
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_reference_store_persists_completes_and_deletes(reference_root) -> None:
    root = reference_root
    store = ReferenceStore(root, maximum_references=3)
    created = store.add_reference(
        name="Blue mug",
        view="front",
        image_bgr=_reference_image(),
        embedding=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        quality_score=0.9,
        duplicate_similarity=0.99,
    )
    updated = store.add_reference(
        name="",
        view="side",
        image_bgr=_reference_image(),
        embedding=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        quality_score=0.8,
        duplicate_similarity=0.99,
        object_id=created.object_id,
    )
    completed = store.complete(created.object_id)

    assert updated.name == "Blue mug"
    assert completed.completed is True
    assert len(completed.references) == 2

    restored = ReferenceStore(root, maximum_references=3)
    reference_set = restored.reference_set(created.object_id)
    assert reference_set.embeddings.shape == (2, 3)
    assert reference_set.registered_object.completed is True

    restored.delete(created.object_id)
    assert restored.list_objects() == []
    assert not (root / "images" / created.object_id).exists()
    assert not (root / "embeddings" / created.object_id).exists()


def test_reference_store_rejects_near_duplicate_view(reference_root) -> None:
    store = ReferenceStore(reference_root)
    created = store.add_reference(
        name="Part A",
        view="front",
        image_bgr=_reference_image(),
        embedding=np.array([1.0, 0.0], dtype=np.float32),
        quality_score=1.0,
        duplicate_similarity=0.98,
    )

    with pytest.raises(ValueError, match="too similar"):
        store.add_reference(
            name="Part A",
            view="front again",
            image_bgr=_reference_image(),
            embedding=np.array([0.999, 0.001], dtype=np.float32),
            quality_score=1.0,
            duplicate_similarity=0.98,
            object_id=created.object_id,
        )
