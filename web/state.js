export const state = {
  view: "annotated",
  config: null,
  telemetry: null,
  socketConnected: false,
  references: [],
  activeObjectId: null,
  registrationObjectId: null,
  registrationMode: "single",
};

export function setConfig(config) {
  state.config = config;
  window.dispatchEvent(new CustomEvent("axion:config", { detail: config }));
}

export function setTelemetry(telemetry) {
  state.telemetry = telemetry;
  window.dispatchEvent(new CustomEvent("axion:telemetry", { detail: telemetry }));
}
