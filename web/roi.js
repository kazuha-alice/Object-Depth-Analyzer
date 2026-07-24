export class RoiEditor {
  constructor(canvas, image, callbacks = {}) {
    this.canvas = canvas;
    this.image = image;
    this.context = canvas.getContext("2d");
    this.points = [];
    this.drawing = false;
    this.callbacks = callbacks;
    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement);
    canvas.addEventListener("click", (event) => this.onClick(event));
    window.addEventListener("axion:config", (event) => {
      if (!this.drawing) {
        this.points = (event.detail.roi_points || []).map(([x, y]) => ({ x, y }));
        this.draw();
      }
    });
  }

  imageRect() {
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    const naturalWidth = this.image.naturalWidth || 1280;
    const naturalHeight = this.image.naturalHeight || 720;
    const scale = Math.min(width / naturalWidth, height / naturalHeight);
    const renderedWidth = naturalWidth * scale;
    const renderedHeight = naturalHeight * scale;
    return {
      x: (width - renderedWidth) / 2,
      y: (height - renderedHeight) / 2,
      width: renderedWidth,
      height: renderedHeight,
    };
  }

  resize() {
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.max(1, Math.round(this.canvas.clientWidth * ratio));
    this.canvas.height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.draw();
  }

  start() {
    this.points = [];
    this.drawing = true;
    this.canvas.classList.add("drawing");
    this.draw();
    this.callbacks.onChange?.(this);
  }

  stop() {
    this.drawing = false;
    this.canvas.classList.remove("drawing");
    this.draw();
    this.callbacks.onChange?.(this);
  }

  clear() {
    this.points = [];
    this.stop();
  }

  undo() {
    this.points.pop();
    this.draw();
    this.callbacks.onChange?.(this);
  }

  normalizedPoints() {
    return this.points.map(({ x, y }) => [Number(x.toFixed(6)), Number(y.toFixed(6))]);
  }

  onClick(event) {
    if (!this.drawing || this.points.length >= 16) return;
    const bounds = this.canvas.getBoundingClientRect();
    const rect = this.imageRect();
    const localX = event.clientX - bounds.left;
    const localY = event.clientY - bounds.top;
    if (localX < rect.x || localX > rect.x + rect.width || localY < rect.y || localY > rect.y + rect.height) return;
    this.points.push({
      x: Math.min(1, Math.max(0, (localX - rect.x) / rect.width)),
      y: Math.min(1, Math.max(0, (localY - rect.y) / rect.height)),
    });
    this.draw();
    this.callbacks.onChange?.(this);
  }

  draw() {
    const context = this.context;
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    context.clearRect(0, 0, width, height);
    if (!this.points.length) return;

    const rect = this.imageRect();
    const points = this.points.map(({ x, y }) => ({
      x: rect.x + x * rect.width,
      y: rect.y + y * rect.height,
    }));
    context.lineWidth = 2;
    context.strokeStyle = "#4ef0c6";
    context.fillStyle = "rgba(78, 240, 198, 0.11)";
    context.shadowColor = "rgba(78, 240, 198, 0.7)";
    context.shadowBlur = 10;
    context.beginPath();
    context.moveTo(points[0].x, points[0].y);
    for (const point of points.slice(1)) context.lineTo(point.x, point.y);
    if (!this.drawing && points.length >= 3) context.closePath();
    context.fill();
    context.stroke();
    context.shadowBlur = 0;

    for (const [index, point] of points.entries()) {
      context.beginPath();
      context.fillStyle = "#effffb";
      context.arc(point.x, point.y, 5, 0, Math.PI * 2);
      context.fill();
      context.fillStyle = "#07110f";
      context.font = "700 8px Inter, sans-serif";
      context.textAlign = "center";
      context.textBaseline = "middle";
      context.fillText(String(index + 1), point.x, point.y + 0.5);
    }
  }
}
