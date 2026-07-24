import { api } from "./api.js";
import { bindControls } from "./controls.js";
import { RoiEditor } from "./roi.js";
import { setConfig, setTelemetry, state } from "./state.js";

const $ = (id) => document.getElementById(id);
const streamImage = $("streamImage");
const viewportShell = $("viewportShell");
const roiInstruction = $("roiInstruction");

function toast(message, type = "info") {
  const element = document.createElement("div");
  element.className = `toast ${type}`;
  element.textContent = message;
  $("toastStack").appendChild(element);
  setTimeout(() => element.remove(), 4200);
}

function setView(view) {
  state.view = view;
  document.querySelectorAll(".view-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.view === view);
  });
  viewportShell.style.aspectRatio = view === "split" ? "32 / 9" : "16 / 9";
  streamImage.src = api.streamUrl(view);
}

function statusChip(name, value) {
  const idMap = { camera: "cameraStatus", depth: "depthStatus", detection: "detectionStatus", socket: "socketStatus" };
  const output = $(idMap[name]);
  if (!output) return;
  output.textContent = String(value).replaceAll("_", " ");
  const chip = output.closest(".status-chip");
  chip.classList.remove("ready", "online", "loading", "waiting_for_roi", "failed", "offline", "disabled", "stopped");
  chip.classList.add(String(value));
}

function format(value, digits = 1) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

function renderDetections(packet) {
  const detections = packet?.detections || [];
  $("detectionCount").textContent = `${detections.length} object${detections.length === 1 ? "" : "s"}`;
  const body = $("detectionTableBody");
  body.innerHTML = "";
  if (!detections.length) {
    body.innerHTML = '<tr class="empty-row"><td colspan="7">No object detected inside the active ROI.</td></tr>';
    $("targetDistance").textContent = "—";
    $("targetDimensions").textContent = "No measured object";
    return;
  }

  detections.forEach((detection) => {
    const m = detection.measurement;
    const row = document.createElement("tr");
    row.innerHTML = `
      <td><strong>${detection.class_name}</strong></td>
      <td>${format(detection.confidence * 100, 1)}%</td>
      <td>${m ? `${format(m.distance_m, 2)} m` : "—"}</td>
      <td>${m ? `${format(m.width_m, 2)} m` : "—"}</td>
      <td>${m ? `${format(m.height_m, 2)} m` : "—"}</td>
      <td>${m ? `${format(m.depth_m, 2)} m` : "—"}</td>
      <td>${m ? m.center_camera_xyz_m.map((v) => format(v, 2)).join(", ") : "—"}</td>`;
    body.appendChild(row);
  });

  const selected = detections[0].measurement;
  $("targetDistance").textContent = selected ? format(selected.distance_m, 2) : "—";
  $("targetDimensions").textContent = selected
    ? `W ${format(selected.width_m, 2)} · H ${format(selected.height_m, 2)} · D ${format(selected.depth_m, 2)} m`
    : "Depth not ready";
}

function renderTelemetry(data) {
  setTelemetry(data);
  statusChip("camera", data.status.camera === "ready" ? "ready" : data.status.camera);
  statusChip("depth", data.status.depth);
  statusChip("detection", data.status.detection);

  $("rgbFps").textContent = format(data.rgb.fps, 1);
  $("rgbLatency").textContent = `${format(data.rgb.processing_ms, 1)} ms processing`;
  $("depthFps").textContent = format(data.depth.fps, 1);
  $("depthLatency").textContent = `${format(data.depth.inference_ms, 1)} ms inference`;
  $("detectionFps").textContent = format(data.detection.fps, 1);
  $("detectionLatency").textContent = `${format(data.detection.inference_ms, 1)} ms inference`;
  $("frameSequence").textContent = `FRAME ${data.latest_detection.source_sequence ?? "—"}`;
  $("enhancerName").textContent = data.status.enhancer;
  $("depthModelName").textContent = data.status.depth_model;
  $("detectorName").textContent = data.status.detection_model;
  renderDetections(data.latest_detection);
}

function connectSocket() {
  const socket = api.telemetrySocket();
  socket.addEventListener("open", () => statusChip("socket", "online"));
  socket.addEventListener("message", (event) => renderTelemetry(JSON.parse(event.data)));
  socket.addEventListener("close", () => {
    statusChip("socket", "offline");
    setTimeout(connectSocket, 1300);
  });
  socket.addEventListener("error", () => socket.close());
}

async function main() {
  bindControls();
  setView("annotated");
  document.querySelectorAll(".view-button").forEach((button) => {
    button.addEventListener("click", () => setView(button.dataset.view));
  });

  const editor = new RoiEditor($("roiCanvas"), streamImage, {
    onChange(instance) {
      $("undoRoiButton").disabled = instance.points.length === 0;
      $("applyRoiButton").disabled = instance.points.length < 3;
      $("roiStateLabel").textContent = instance.drawing
        ? `${instance.points.length} point${instance.points.length === 1 ? "" : "s"}`
        : instance.points.length >= 3 ? "Target ROI locked" : "No target selected";
    },
  });

  $("drawRoiButton").addEventListener("click", () => {
    if (state.view !== "annotated" && state.view !== "rgb") setView("annotated");
    editor.start();
    roiInstruction.classList.remove("hidden");
  });
  $("undoRoiButton").addEventListener("click", () => editor.undo());
  $("applyRoiButton").addEventListener("click", async () => {
    try {
      await api.setRoi(editor.normalizedPoints());
      editor.stop();
      roiInstruction.classList.add("hidden");
      const config = await api.getConfig();
      setConfig(config);
      toast("Target ROI locked. YOLO26 will detect inside this polygon.");
    } catch (error) {
      toast(error.message, "error");
    }
  });
  $("clearRoiButton").addEventListener("click", async () => {
    try {
      await api.clearRoi();
      editor.clear();
      roiInstruction.classList.add("hidden");
      setConfig(await api.getConfig());
      toast("Target ROI cleared.");
    } catch (error) {
      toast(error.message, "error");
    }
  });

  window.addEventListener("axion:error", (event) => toast(event.detail, "error"));
  try {
    setConfig(await api.getConfig());
    renderTelemetry(await api.getTelemetry());
  } catch (error) {
    toast(error.message, "error");
  }
  connectSocket();
}

main();
