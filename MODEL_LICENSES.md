# Model and data notices

This file records the externally supplied model used by the active object
detection and reference-matching pipeline. Model files are runtime assets and
must not be committed to this repository.

## facebook/detr-resnet-50-panoptic

- Upstream model: <https://huggingface.co/facebook/detr-resnet-50-panoptic>
- Architecture/project: <https://github.com/facebookresearch/detr>
- Declared license: Apache License 2.0
- Training data: COCO 2017 panoptic
- Local runtime directory: `models/facebook/detr-resnet-50-panoptic/`

The Hugging Face model card was written by the Hugging Face team rather than
the original DETR authors. Review the current model card, Apache-2.0 terms,
COCO dataset terms, intended uses, and limitations before distribution or
deployment.

This project uses the checkpoint in two ways:

1. DETR generates full-frame object candidates and bounding boxes.
2. The checkpoint's ResNet-50 backbone generates normalized feature vectors
   for registered references and live candidate crops.

The model has a fixed training taxonomy and does not natively learn an
arbitrary user-provided object. Reference similarity is an application-level
retrieval heuristic and may confuse visually similar instances.

## Application license

The application source is licensed under the repository's `LICENSE`
(GPL-3.0). Third-party Python packages and model artifacts retain their own
licenses; the repository license does not replace those terms.
