async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      message = body.detail || message;
    } catch (_) {}
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

export const api = {
  getConfig: () => request("/api/config"),
  updateConfig: (payload) => request("/api/config", { method: "PATCH", body: JSON.stringify(payload) }),
  setRoi: (points) => request("/api/roi", { method: "PUT", body: JSON.stringify({ points }) }),
  clearRoi: () => request("/api/roi", { method: "DELETE" }),
  getTelemetry: () => request("/api/telemetry"),
  streamUrl: (view) => `/api/stream/${view}.mjpg?t=${Date.now()}`,
  telemetrySocket() {
    const protocol = location.protocol === "https:" ? "wss" : "ws";
    return new WebSocket(`${protocol}://${location.host}/ws/telemetry`);
  },
};
