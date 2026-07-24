# Object Depth Analyzer

## AXION Vision Deck — Test Build

Real-time AI vision system for registered-target detection and tracking, depth
heatmap generation, 3D bounding-box visualization, dimension estimation, and
camera-distance measurement.

A modular Windows/Python 3.14 perception stack combining:

- Logitech 720p camera capture
- CUDA RGB enhancement
- Intel ZoeDepth monocular metric-depth estimation
- Temperature-style metric-depth visualization with a labelled range bar
- DETR panoptic candidate detection with target-specific ResNet matching
- Single-crop and multi-angle object registration
- Approximate 3D cuboid projection
- Object distance and W/H/D estimation
- FastAPI real-time control WebApp

## Architecture

```text
CameraCapture
  ├── Raw latest-frame buffer ──> ZoeDepth worker ──> metric depth buffer
  └── RGB enhancer ─────────────> enhanced frame buffer
                                   ├──> DETR candidate detection
                                   │     -> ResNet reference similarity
                                   │     -> stable registered-target box
                                   └──> Web MJPEG composer

Browser
  ├── MJPEG RGB / depth / fusion / annotated stream
  ├── WebSocket telemetry
  ├── Crop and multi-angle target registration
  └── Live PATCH controls
```

The workers use single-slot latest-frame buffers. Old frames are discarded instead of queued, preventing latency buildup.

## Install

The test build uses standard `opencv-python`, not both OpenCV wheel variants. Clean the environment first:

```powershell
.\python.bat -m pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless
.\python.bat -m pip install -r requirements.txt
```

Create configuration:

```powershell
Copy-Item .env.example .env
```

## Run

```powershell
.\python.bat main.py
```

The application opens at:

```text
http://127.0.0.1:8080
```

Manual options:

```powershell
.\python.bat main.py --host 0.0.0.0 --port 8080 --no-browser
```

## Target registration and matching

DETR finds candidate regions, but the selected target is identified by visual
similarity against persistent reference embeddings. A COCO class label alone
never decides the match.

### Single crop

1. Open the `Detect` view and enter a target name.
2. Click **Select object crop** and draw 3–16 points tightly around the object.
3. Lock the crop and click **Register selected crop**.
4. The current enhanced frame is cropped, quality-checked, embedded with the
   loaded DETR ResNet backbone, saved, and activated for matching.

### Multi-angle

1. Select **Multi-angle** in the Detection panel.
2. Place the target in the fixed registration frame.
3. Choose an angle and capture several distinct views.
4. Rotate/reposition the object and repeat. Near-duplicate or unusable images
   are rejected.
5. Click **Complete registration**. Fewer than all suggested angles are valid
   when the captured views are sufficiently useful.

Generated images, embeddings, and the reference manifest are stored under
`data/object_references/`, which is excluded from Git.

During live matching, DETR proposes full-frame candidates. Candidate crops are
batch-embedded, compared against cached reference embeddings, filtered by the
similarity threshold, and stabilized between inference frames.

## Depth temperature map

The default `turbo` map is fixed to the configured metric range:

```text
Red / orange = near
Yellow / green = middle range
Cyan / blue = far
```

The stream embeds a vertical bar with metric tick labels. The WebApp can change minimum distance, maximum distance and palette live.

## Object measurements

For the matched registered target:

- Distance = robust median depth inside the inner detection box
- Width = pixel width × distance / camera FX
- Height = pixel height × distance / camera FY
- Depth = robust high-depth percentile − low-depth percentile
- 3D cuboid = projected from estimated camera-space center and W/H/D

These are test-build estimates. Monocular depth plus an uncalibrated FOV is not metrology.

For meaningful dimensions, calibrate the camera and fill:

```env
VIDEO_CAMERA_FX=<pixels>
VIDEO_CAMERA_FY=<pixels>
VIDEO_CAMERA_CX=<pixels>
VIDEO_CAMERA_CY=<pixels>
```

## Models

- Depth: `Intel/zoedepth-nyu`
- Candidate detection/segmentation: `facebook/detr-resnet-50-panoptic`
- Identity embedding: the ResNet-50 backbone from the loaded DETR checkpoint

The model is loaded once in the detection worker. CUDA is selected
automatically when available; CPU is used when CUDA is unavailable or fails.
The local checkpoint directory is
`models/facebook/detr-resnet-50-panoptic`; otherwise Transformers resolves the
configured Hugging Face model ID.

Reference matching is instance retrieval, not training. Similar-looking objects
can still be confused, and DETR cannot match an object it does not propose as a
candidate.

## Detection configuration

The main startup settings are exposed in `.env`:

```env
DETR_MODEL_ID=facebook/detr-resnet-50-panoptic
DETECTION_CONFIDENCE_THRESHOLD=0.70
REFERENCE_SIMILARITY_THRESHOLD=0.80
INFERENCE_FRAME_INTERVAL=3
MAX_REFERENCE_IMAGES=12
DEVICE=auto
```

The `VIDEO_*` equivalents shown in `.env.example` are also supported and remain
the project's canonical names. Confidence, similarity, duplicate suppression,
tracking stability, and inference interval can be adjusted live in the browser.

## Object registration API

```text
POST   /api/object/register-crop
POST   /api/object/register-view
POST   /api/object/complete-registration
GET    /api/object/references
DELETE /api/object/references/{object_id}
POST   /api/object/detection/start
POST   /api/object/detection/stop
GET    /api/object/detection/status
```

Normalized crop points use the same `0.0–1.0` image coordinates as the browser
ROI editor.

`POST /api/object/register-crop`:

```json
{
  "name": "blue inspection bottle",
  "view": "single-crop",
  "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
}
```

`POST /api/object/register-view`:

```json
{
  "object_id": "omit for the first view",
  "name": "blue inspection bottle",
  "view": "left",
  "points": [[0.31, 0.2], [0.69, 0.2], [0.69, 0.8], [0.31, 0.8]]
}
```

Complete a multi-angle set or start an existing completed target by sending its
`object_id`. Invalid crops return 422, a missing live frame or model still
loading returns 409, and unknown object IDs return 404.

## Test

```powershell
.\python.bat -m pytest -q
.\python.bat tests\validate_detr_setup.py
.\python.bat tests\validate_detr_setup.py --device cpu
```

The first command runs the CPU-safe unit/API suite. The second loads the real
checkpoint and executes both reference embedding and DETR candidate inference;
it uses CUDA automatically when available. The optional third command validates
the explicit CPU execution path.

## Development warning

Do not use the estimated dimensions or monocular distance as the sole signal for:

- robot safety stopping
- collision avoidance
- precision grasping
- CNC/tool alignment
- calibrated metrology

Use calibrated intrinsics plus stereo, RGB-D, ToF, LiDAR or known scene geometry for the development build.

## License note

The repository is GPL-3.0. The configured DETR checkpoint is distributed by
Meta on Hugging Face; review its model card and upstream dataset/license terms
before deployment. See [`MODEL_LICENSES.md`](MODEL_LICENSES.md) for the recorded
model and training-data notices. Hugging Face Transformers and PyTorch retain
their own licenses.
