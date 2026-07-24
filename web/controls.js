import { api } from "./api.js";
import { setConfig } from "./state.js";

const controlMap = {
  detectionEnabled: ["detection_enabled", "checked"],
  detectionRoiOnly: ["detection_roi_only", "checked"],
  detectionShow3d: ["detection_show_3d_box", "checked"],
  detectionClassFilter: ["detection_class_filter", "value"],
  detectionSelectMode: ["detection_select_mode", "value"],
  detectionConfidence: ["detection_confidence", "number"],
  detectionIou: ["detection_iou", "number"],
  detectionTargetFps: ["detection_target_fps", "number"],
  depthPalette: ["depth_palette", "value"],
  depthMin: ["depth_visual_min_meters", "number"],
  depthMax: ["depth_visual_max_meters", "number"],
  depthTargetFps: ["depth_target_fps", "number"],
  depthTemporal: ["depth_temporal_alpha", "number"],
  depthOverlay: ["overlay_depth_alpha", "number"],
  rgbWhiteBalance: ["rgb_white_balance", "checked"],
  rgbContrast: ["rgb_contrast", "number"],
  rgbGamma: ["rgb_gamma", "number"],
  rgbSaturation: ["rgb_saturation", "number"],
  rgbVibrance: ["rgb_vibrance", "number"],
  rgbSharpen: ["rgb_sharpen_amount", "number"],
  rgbDenoise: ["rgb_denoise_strength", "number"],
};

const outputMap = {
  detectionConfidence: ["detectionConfidenceValue", (v) => Number(v).toFixed(2)],
  detectionIou: ["detectionIouValue", (v) => Number(v).toFixed(2)],
  detectionTargetFps: ["detectionTargetFpsValue", (v) => `${Math.round(v)} FPS`],
  depthMin: ["depthMinValue", (v) => `${Number(v).toFixed(2)} m`],
  depthMax: ["depthMaxValue", (v) => `${Number(v).toFixed(1)} m`],
  depthTargetFps: ["depthTargetFpsValue", (v) => `${Math.round(v)} FPS`],
  depthTemporal: ["depthTemporalValue", (v) => Number(v).toFixed(2)],
  depthOverlay: ["depthOverlayValue", (v) => `${Math.round(v * 100)}%`],
  rgbContrast: ["rgbContrastValue", (v) => Number(v).toFixed(2)],
  rgbGamma: ["rgbGammaValue", (v) => Number(v).toFixed(2)],
  rgbSaturation: ["rgbSaturationValue", (v) => Number(v).toFixed(2)],
  rgbVibrance: ["rgbVibranceValue", (v) => Number(v).toFixed(2)],
  rgbSharpen: ["rgbSharpenValue", (v) => Number(v).toFixed(2)],
  rgbDenoise: ["rgbDenoiseValue", (v) => Number(v).toFixed(2)],
};

let saveTimer = null;
let pending = {};

function controlValue(element, type) {
  if (type === "checked") return element.checked;
  if (type === "number") return Number(element.value);
  return element.value;
}

function updateOutput(id, value) {
  const output = outputMap[id];
  if (!output) return;
  document.getElementById(output[0]).textContent = output[1](value);
}

async function flush() {
  const payload = pending;
  pending = {};
  if (!Object.keys(payload).length) return;
  const status = document.getElementById("saveState");
  status.textContent = "Applying";
  status.className = "save-state saving";
  try {
    const config = await api.updateConfig(payload);
    setConfig(config);
    status.textContent = "Synced";
    status.className = "save-state";
  } catch (error) {
    status.textContent = "Rejected";
    status.className = "save-state error";
    window.dispatchEvent(new CustomEvent("axion:error", { detail: error.message }));
  }
}

function schedule(key, value) {
  pending[key] = value;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(flush, 180);
}

export function bindControls() {
  for (const [id, [key, type]] of Object.entries(controlMap)) {
    const element = document.getElementById(id);
    if (!element) continue;
    const event = type === "value" && element.tagName === "INPUT" ? "change" : "input";
    element.addEventListener(event, () => {
      const value = controlValue(element, type);
      updateOutput(id, value);
      schedule(key, value);
    });
    if (["checkbox", "select-one"].includes(element.type)) {
      element.addEventListener("change", () => {
        const value = controlValue(element, type);
        updateOutput(id, value);
        schedule(key, value);
      });
    }
  }

  document.querySelectorAll(".tab-button").forEach((button) => {
    button.addEventListener("click", () => {
      const tab = button.dataset.tab;
      document.querySelectorAll(".tab-button").forEach((item) => item.classList.toggle("active", item === button));
      document.querySelectorAll(".tab-content").forEach((panel) => panel.classList.toggle("active", panel.dataset.tabPanel === tab));
    });
  });

  window.addEventListener("axion:config", (event) => hydrateControls(event.detail));
}

export function hydrateControls(config) {
  for (const [id, [key, type]] of Object.entries(controlMap)) {
    const element = document.getElementById(id);
    if (!element || config[key] === undefined) continue;
    if (type === "checked") element.checked = Boolean(config[key]);
    else element.value = config[key];
    updateOutput(id, config[key]);
  }
  document.getElementById("legendMin").textContent = `${Number(config.depth_visual_min_meters).toFixed(2)} m`;
  document.getElementById("legendMax").textContent = `${Number(config.depth_visual_max_meters).toFixed(1)} m`;
}
