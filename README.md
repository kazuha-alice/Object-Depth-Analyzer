# Object Depth Analyzer

## AXION Vision Deck — Test Build

Real-time AI vision system for object detection, ROI tracking, depth heatmap
generation, 3D bounding-box visualization, dimension estimation, and
camera-distance measurement.

A modular Windows/Python 3.14 perception stack combining:

- Logitech 720p camera capture
- CUDA RGB enhancement
- Intel ZoeDepth monocular metric-depth estimation
- Temperature-style metric-depth visualization with a labelled range bar
- Ultralytics YOLO26 ROI-only object detection
- Approximate 3D cuboid projection
- Object distance and W/H/D estimation
- FastAPI real-time control WebApp

## Architecture

```text
CameraCapture
  ├── Raw latest-frame buffer ──> ZoeDepth worker ──> metric depth buffer
  └── RGB enhancer ─────────────> enhanced frame buffer ──> YOLO26 ROI worker
                                                   └──────> Web MJPEG composer

Browser
  ├── MJPEG RGB / depth / fusion / annotated stream
  ├── WebSocket telemetry
  ├── Polygon ROI editor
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

## ROI workflow

1. Open the `Detect` view.
2. Click **Draw target ROI**.
3. Click 3–16 points around one target object.
4. Click **Lock ROI**.
5. YOLO26 runs on the polygon crop only.
6. Default `best` mode keeps only the highest-confidence object inside the ROI.

The UI can switch to `all` mode to keep every detection inside the polygon.

## Depth temperature map

The default `turbo` map is fixed to the configured metric range:

```text
Red / orange = near
Yellow / green = middle range
Cyan / blue = far
```

The stream embeds a vertical bar with metric tick labels. The WebApp can change minimum distance, maximum distance and palette live.

## Object measurements

For every selected YOLO detection:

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
- Detection repository: `Ultralytics/YOLO26`
- Detection checkpoint: `yolo26n.pt`

YOLO26 is downloaded from Hugging Face first. If that download fails, the official Ultralytics automatic download path is used.

## Test

```powershell
.\python.bat -m pytest -q
```

## Development warning

Do not use the estimated dimensions or monocular distance as the sole signal for:

- robot safety stopping
- collision avoidance
- precision grasping
- CNC/tool alignment
- calibrated metrology

Use calibrated intrinsics plus stereo, RGB-D, ToF, LiDAR or known scene geometry for the development build.

## License note

Ultralytics YOLO26 code and weights are distributed under Ultralytics licensing terms, including AGPL-3.0 for the open-source package. Review licensing before commercial or closed-source deployment.
