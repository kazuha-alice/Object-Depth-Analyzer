import { api } from "./api.js";
import { bindControls } from "./controls.js";
import { RoiEditor } from "./roi.js";
import { setConfig, setTelemetry, state } from "./state.js";

const $ = (id) => document.getElementById(id);
const streamImage = $("streamImage");
const viewportShell = $("viewportShell");
const roiInstruction = $("roiInstruction");
const registrationFrame = $("registrationFrame");
const MULTI_ANGLE_POINTS = [
  [0.31, 0.20],
  [0.69, 0.20],
  [0.69, 0.80],
  [0.31, 0.80],
];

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
  chip.classList.remove("ready", "online", "loading", "waiting_for_reference", "failed", "offline", "disabled", "stopped");
  chip.classList.add(String(value));
}

function format(value, digits = 1) {
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

function addCell(row, value, strong = false) {
  const cell = document.createElement("td");
  const content = strong ? document.createElement("strong") : cell;
  if (strong) cell.appendChild(content);
  content.textContent = value;
  row.appendChild(cell);
}

function renderDetections(packet) {
  const detections = packet?.detections || [];
  $("detectionCount").textContent = `${detections.length} match${detections.length === 1 ? "" : "es"}`;
  const body = $("detectionTableBody");
  body.replaceChildren();
  if (!detections.length) {
    const row = document.createElement("tr");
    row.className = "empty-row";
    const cell = document.createElement("td");
    cell.colSpan = 7;
    cell.textContent = state.activeObjectId
      ? "The registered target is not currently matched."
      : "Register or select a target to begin identity matching.";
    row.appendChild(cell);
    body.appendChild(row);
    $("targetDistance").textContent = "—";
    $("targetDimensions").textContent = "No matched target";
    return;
  }

  detections.forEach((detection) => {
    const measurement = detection.measurement;
    const row = document.createElement("tr");
    addCell(row, detection.class_name, true);
    addCell(row, detection.detr_class_name || "unknown");
    addCell(row, `${format(detection.confidence * 100, 1)}%${detection.tracking_only ? " · track" : ""}`);
    addCell(row, `${format(detection.similarity * 100, 1)}%`);
    addCell(row, detection.matched_reference_view || "—");
    addCell(row, measurement ? `${format(measurement.distance_m, 2)} m` : "—");
    addCell(
      row,
      measurement
        ? `${format(measurement.width_m, 2)} × ${format(measurement.height_m, 2)} × ${format(measurement.depth_m, 2)} m`
        : "—",
    );
    body.appendChild(row);
  });

  const selected = detections[0].measurement;
  $("targetDistance").textContent = selected ? format(selected.distance_m, 2) : "—";
  $("targetDimensions").textContent = selected
    ? `W ${format(selected.width_m, 2)} · H ${format(selected.height_m, 2)} · D ${format(selected.depth_m, 2)} m`
    : "Depth not aligned";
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
  $("detectionLatency").textContent = `${format(data.detection.inference_ms, 1)} ms match cycle`;
  $("frameSequence").textContent = `FRAME ${data.latest_detection.source_sequence ?? "—"}`;
  $("enhancerName").textContent = data.status.enhancer;
  $("depthModelName").textContent = data.status.depth_model;
  $("detectorName").textContent = data.status.detection_model;
  const active = data.object_detection?.active_object;
  state.activeObjectId = data.object_detection?.active_object_id || null;
  $("activeTargetName").textContent = active?.name || "None selected";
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

function objectName() {
  const value = $("objectName").value.trim();
  if (!value) throw new Error("Enter a name for the target object.");
  return value;
}

function selectedObjectId() {
  if (state.activeObjectId) return state.activeObjectId;
  const registration = state.references.find(
    (item) => item.object_id === state.registrationObjectId,
  );
  return registration?.completed ? registration.object_id : null;
}

function setRegistrationMode(mode) {
  state.registrationMode = mode;
  document.querySelectorAll(".registration-mode-button").forEach((button) => {
    button.classList.toggle("active", button.dataset.registrationMode === mode);
  });
  document.querySelectorAll(".registration-method").forEach((panel) => {
    panel.classList.toggle("active", panel.dataset.registrationPanel === mode);
  });
  registrationFrame.classList.toggle("hidden", mode !== "multi");
  roiInstruction.classList.add("hidden");
  if (mode === "multi") {
    if (state.view !== "annotated" && state.view !== "rgb") setView("annotated");
    $("registrationPrompt").textContent = `Capture: ${$("registrationView").value.replaceAll("-", " ")}`;
  }
}

function renderReferences(payload) {
  state.references = payload.objects || [];
  state.activeObjectId = payload.active_object_id || null;
  const totalViews = state.references.reduce((total, object) => total + object.references.length, 0);
  $("referenceCount").textContent = `${totalViews} view${totalViews === 1 ? "" : "s"}`;
  $("registerCropButton").disabled = !payload.model_ready;
  $("captureViewButton").disabled = !payload.model_ready;

  const list = $("referenceList");
  list.replaceChildren();
  if (!state.references.length) {
    const empty = document.createElement("p");
    empty.className = "reference-empty";
    empty.textContent = payload.model_ready
      ? "No registered targets yet."
      : "DETR is loading; registration will unlock when ready.";
    list.appendChild(empty);
  }

  state.references.forEach((registered) => {
    const card = document.createElement("div");
    card.className = `reference-object${registered.object_id === state.activeObjectId ? " active" : ""}`;
    const identity = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = registered.name;
    const detail = document.createElement("small");
    const views = registered.references.map((item) => item.view).join(", ");
    detail.textContent = `${registered.references.length} view${registered.references.length === 1 ? "" : "s"} · ${views || "incomplete"}`;
    identity.append(name, detail);

    const actions = document.createElement("div");
    actions.className = "reference-object-actions";
    const use = document.createElement("button");
    use.dataset.action = "use";
    use.dataset.objectId = registered.object_id;
    use.textContent = "Use";
    use.disabled = !registered.completed;
    const add = document.createElement("button");
    add.dataset.action = "add-view";
    add.dataset.objectId = registered.object_id;
    add.textContent = "Add view";
    const remove = document.createElement("button");
    remove.dataset.action = "delete";
    remove.dataset.objectId = registered.object_id;
    remove.textContent = "Delete";
    actions.append(use, add, remove);
    card.append(identity, actions);
    list.appendChild(card);
  });

  const selected = selectedObjectId();
  $("startDetectionButton").disabled = !selected;
  $("completeRegistrationButton").disabled = !state.registrationObjectId;
  const activeObject = state.references.find((item) => item.object_id === state.activeObjectId);
  $("activeTargetName").textContent = activeObject?.name || "None selected";
}

async function refreshReferences() {
  renderReferences(await api.getReferences());
}

function bindReferenceActions() {
  $("referenceList").addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    const objectId = button.dataset.objectId;
    const registered = state.references.find((item) => item.object_id === objectId);
    try {
      if (button.dataset.action === "use") {
        await api.startDetection(objectId);
        state.activeObjectId = objectId;
        state.registrationObjectId = null;
        toast(`Matching ${registered?.name || "registered target"}.`);
      } else if (button.dataset.action === "add-view") {
        state.registrationObjectId = objectId;
        $("objectName").value = registered?.name || "";
        setRegistrationMode("multi");
        toast("Continue capturing distinct views for this target.");
      } else if (button.dataset.action === "delete") {
        await api.deleteReferences(objectId);
        if (state.registrationObjectId === objectId) state.registrationObjectId = null;
        if (state.activeObjectId === objectId) state.activeObjectId = null;
        toast("Registered target deleted.");
      }
      await refreshReferences();
    } catch (error) {
      toast(error.message, "error");
    }
  });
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
        ? `${instance.points.length} crop point${instance.points.length === 1 ? "" : "s"}`
        : instance.points.length >= 3 ? "Object crop locked" : "No crop selected";
    },
  });

  $("drawRoiButton").addEventListener("click", () => {
    setRegistrationMode("single");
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
      setConfig(await api.getConfig());
      toast("Object crop locked. Register it from the Detection panel.");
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
      toast("Registration crop cleared.");
    } catch (error) {
      toast(error.message, "error");
    }
  });

  document.querySelectorAll(".registration-mode-button").forEach((button) => {
    button.addEventListener("click", () => setRegistrationMode(button.dataset.registrationMode));
  });
  $("registrationView").addEventListener("change", () => {
    $("registrationPrompt").textContent = `Capture: ${$("registrationView").value.replaceAll("-", " ")}`;
  });

  $("registerCropButton").addEventListener("click", async () => {
    try {
      const points = state.config?.roi_points || [];
      if (points.length < 3) throw new Error("Select and lock an object crop first.");
      const result = await api.registerCrop({ name: objectName(), points, view: "single-crop" });
      state.activeObjectId = result.object.object_id;
      state.registrationObjectId = null;
      await refreshReferences();
      toast("Target registered. DETR identity matching is active.");
    } catch (error) {
      toast(error.message, "error");
    }
  });

  $("captureViewButton").addEventListener("click", async () => {
    try {
      const result = await api.registerView({
        name: objectName(),
        object_id: state.registrationObjectId,
        view: $("registrationView").value,
        points: MULTI_ANGLE_POINTS,
      });
      state.registrationObjectId = result.object.object_id;
      await refreshReferences();
      toast(`Captured ${$("registrationView").value.replaceAll("-", " ")} view.`);
    } catch (error) {
      toast(error.message, "error");
    }
  });

  $("completeRegistrationButton").addEventListener("click", async () => {
    try {
      if (!state.registrationObjectId) throw new Error("Capture at least one view first.");
      const result = await api.completeRegistration(state.registrationObjectId);
      state.activeObjectId = result.object.object_id;
      state.registrationObjectId = null;
      setRegistrationMode("single");
      await refreshReferences();
      toast("Multi-angle registration complete. Target matching is active.");
    } catch (error) {
      toast(error.message, "error");
    }
  });

  $("startDetectionButton").addEventListener("click", async () => {
    try {
      const objectId = selectedObjectId();
      if (!objectId) throw new Error("Select a registered target first.");
      await api.startDetection(objectId);
      state.activeObjectId = objectId;
      state.registrationObjectId = null;
      await refreshReferences();
      toast("Target matching started.");
    } catch (error) {
      toast(error.message, "error");
    }
  });
  $("stopDetectionButton").addEventListener("click", async () => {
    try {
      await api.stopDetection();
      toast("Target matching stopped.");
    } catch (error) {
      toast(error.message, "error");
    }
  });
  bindReferenceActions();

  window.addEventListener("axion:error", (event) => toast(event.detail, "error"));
  try {
    setConfig(await api.getConfig());
    await refreshReferences();
    renderTelemetry(await api.getTelemetry());
  } catch (error) {
    toast(error.message, "error");
  }
  connectSocket();
}

main();
