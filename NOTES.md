# Test-build implementation notes

## Added layers

```text
video_enhancer/runtime/       Live thread-safe control state
video_enhancer/detection/     YOLO26 ROI inference and 3D measurement
video_enhancer/web/           FastAPI, MJPEG and WebSocket backend
web/                          Browser UI
```

## Live-update parameters

The WebApp updates these without restarting the pipeline:

- RGB contrast, gamma, saturation, vibrance, sharpening and denoise
- RGB white balance
- Depth target FPS, temporal alpha, visual metric range and palette
- Detection enabled state, target FPS, confidence, IoU and class filter
- ROI-only/full-frame mode, best/all selection and 3D cuboid visibility
- Depth/RGB fusion opacity

Model checkpoint, model input size, camera resolution and camera intrinsics remain startup settings in `.env`.

## ROI detection path

```text
Normalized browser polygon
  -> pixel polygon
  -> padded bounding crop
  -> outside-polygon pixels replaced with neutral gray
  -> YOLO26 prediction on crop
  -> coordinates remapped to full frame
  -> detection centers filtered against polygon
  -> best/all selection
```

## 3D estimate path

```text
YOLO 2D box
  + latest metric depth map
  + camera intrinsics/FOV
  -> robust object distance
  -> approximate W/H/depth extent
  -> camera-space XYZ center
  -> projected 8-corner cuboid
```

The cuboid and dimensions are approximate until the camera is calibrated.

## Test-build transport

The browser stream uses MJPEG because it is simple to inspect and debug. The development build should replace it with WebRTC for lower bandwidth, lower latency, hardware encoding and multi-client scaling.
