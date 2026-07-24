# Test-build implementation notes

## Added layers

```text
video_enhancer/runtime/       Live thread-safe control state
video_enhancer/detection/     DETR candidates, reference matching and 3D measurement
video_enhancer/web/           FastAPI, MJPEG and WebSocket backend
web/                          Browser UI
```

## Live-update parameters

The WebApp updates these without restarting the pipeline:

- RGB contrast, gamma, saturation, vibrance, sharpening and denoise
- RGB white balance
- Depth target FPS, temporal alpha, visual metric range and palette
- DETR confidence, candidate duplicate filtering and inference interval
- Reference similarity, tracking stability and 3D cuboid visibility
- Depth/RGB fusion opacity

Model checkpoint, model input size, camera resolution and camera intrinsics remain startup settings in `.env`.

## Registered-target detection path

```text
Single crop or fixed multi-angle registration frame
  -> image quality validation
  -> DETR ResNet backbone embedding
  -> persistent image/embedding reference set

Live full frame
  -> DETR candidate boxes
  -> duplicate suppression
  -> batch candidate-region embeddings
  -> cosine similarity against cached target views
  -> best thresholded target match
  -> stable tracked box between inference frames
```

## 3D estimate path

```text
Matched DETR candidate box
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
