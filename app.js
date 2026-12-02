import {
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32";

const VISION_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

// Contours from MediaPipe's face mesh. Eyes and lips are centered on these
// points, not on a box that reaches the brow or the chin.
const RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173];
const LEFT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398];
const RIGHT_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107];
const LEFT_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336];
const OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409];
const FOREHEAD = 10;
const NOSE_TIP = 1;

const EYE_X = 1.85;
const EYE_Y = 2.45;
const MOUTH_X = 1.28;
const MOUTH_Y = 1.48;
const BROW_X = 1.2;
const FEATHER_INNER = 0.7;

const params = new URLSearchParams(location.search);
const forceCpu = params.has("cpu");
let debug = params.has("debug");
let animMs = 10000;

const $ = (id) => document.getElementById(id);
const modeCamera = $("modeCamera");
const modeUpload = $("modeUpload");
const stage = $("stage");
const frame = $("frame");
const view = $("view");
const viewCtx = view.getContext("2d");
const overlay = $("overlay");
const cardKicker = $("cardKicker");
const cardTitle = $("cardTitle");
const cardBody = $("cardBody");
const cardActions = $("cardActions");
const drop = $("drop");
const pill = $("pill");
const angleValue = $("angleValue");
const angleSlider = $("angle");
const optEyes = $("optEyes");
const optMouth = $("optMouth");
const optBrows = $("optBrows");
const btnUpright = $("btnUpright");
const btnDown = $("btnDown");
const btnAnim = $("btnAnim");
const btnSide = $("btnSide");
const statusEl = $("status");
const fileInput = $("file");
const cam = $("cam");

const sourceCanvas = document.createElement("canvas");
const resultCanvas = document.createElement("canvas");
const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
const resultCtx = resultCanvas.getContext("2d", { willReadFrequently: true });

let landmarker = null;
let runningMode = "IMAGE";
let modePromise = Promise.resolve();
let angle = 180;
let sideOn = false;
let animating = false;
let animStart = 0;
let uiMode = "camera";
let hasPicture = false;
let hasFace = false;
let cameraStream = null;
let cameraOn = false;
let cameraStarting = false;
let token = 0;
let lastTs = 0;
let interval = 34;
let lastProc = 0;
let busy = false;
let displayDirty = false;
let lastUsedLandmarks = null;
let prevLandmarks = null;
let missed = 0;
let lastRegions = [];
let lastFaceAngle = 0;
let queuedFile = null;

cam.playsInline = true;
cam.muted = true;
cam.autoplay = true;

function setStatus(text, kind) {
  if (statusEl.textContent === text && statusEl.dataset.kind === (kind || "")) return;
  statusEl.textContent = text;
  statusEl.dataset.kind = kind || "";
}

function showCard({ kicker, title, body, actions = false, loading = false }) {
  cardKicker.textContent = kicker;
  cardTitle.textContent = title;
  cardBody.textContent = body;
  cardKicker.classList.toggle("is-loading", loading);
  cardActions.hidden = !actions;
  overlay.hidden = false;
  if (!hasPicture) frame.hidden = true;
}

function revealPicture() {
  hasPicture = true;
  overlay.hidden = true;
  frame.hidden = false;
  drop.hidden = true;
}

function setUiMode(mode) {
  uiMode = mode;
  modeCamera.setAttribute("aria-selected", mode === "camera" ? "true" : "false");
  modeUpload.setAttribute("aria-selected", mode === "upload" ? "true" : "false");
}

function refreshAngleUi() {
  const shown = Math.round(angle);
  angleValue.textContent = String(shown);
  angleSlider.value = String(shown);
  angleSlider.style.setProperty("--p", (angle / 180) * 100 + "%");
  angleSlider.setAttribute("aria-valuetext", shown + " degrees");
  btnUpright.classList.toggle("is-current", angle < 90);
  btnDown.classList.toggle("is-current", angle >= 90);
  view.setAttribute(
    "aria-label",
    (sideOn ? "Original and thatcherized faces, rotated " : "Thatcherized face, rotated ") +
      shown +
      " degrees"
  );
}

function setAngle(deg, { fromUser = false } = {}) {
  if (fromUser) stopAnim();
  angle = Math.min(180, Math.max(0, deg));
  refreshAngleUi();
  displayDirty = true;
}

function stopAnim() {
  animating = false;
  btnAnim.textContent = "Animate";
  btnAnim.setAttribute("aria-pressed", "false");
}

function toggleAnim() {
  if (animating) {
    stopAnim();
    return;
  }
  animating = true;
  animStart = performance.now();
  btnAnim.textContent = "Stop";
  btnAnim.setAttribute("aria-pressed", "true");
}

function stepAnim(now) {
  const t = Math.min(1, (now - animStart) / animMs);
  angle = 180 * (1 - t);
  refreshAngleUi();
  displayDirty = true;
  if (t >= 1) stopAnim();
}

function point(landmarks, index, w, h) {
  const p = landmarks[index];
  return { x: p.x * w, y: p.y * h };
}

function centroid(indices, landmarks, w, h) {
  let x = 0;
  let y = 0;
  for (const index of indices) {
    const p = landmarks[index];
    x += p.x * w;
    y += p.y * h;
  }
  return { x: x / indices.length, y: y / indices.length };
}

function localOf(origin, pointXY, theta) {
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  const dx = pointXY.x - origin.x;
  const dy = pointXY.y - origin.y;
  return {
    lx: cos * dx + sin * dy,
    ly: -sin * dx + cos * dy,
  };
}

function localToWorld(center, theta, lx, ly) {
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  return {
    x: center.x + lx * cos - ly * sin,
    y: center.y + lx * sin + ly * cos,
  };
}

function faceUpGap(from, to, theta) {
  return -localOf(from, to, theta).ly;
}

function extents(indices, landmarks, w, h, center, theta) {
  let maxX = 1;
  let maxY = 1;
  for (const index of indices) {
    const local = localOf(center, point(landmarks, index, w, h), theta);
    maxX = Math.max(maxX, Math.abs(local.lx));
    maxY = Math.max(maxY, Math.abs(local.ly));
  }
  return { maxX, maxY };
}

function coverRadius(maxAbs, expand, cap) {
  const minRad = maxAbs / FEATHER_INNER;
  let rad = Math.max(maxAbs * expand, minRad);
  if (cap && cap > 0) rad = Math.min(rad, Math.max(cap, minRad));
  return rad;
}

function faceAngleOf(landmarks, w, h) {
  const left = centroid(LEFT_EYE, landmarks, w, h);
  const right = centroid(RIGHT_EYE, landmarks, w, h);
  let theta = Math.atan2(left.y - right.y, left.x - right.x);
  const mid = { x: (left.x + right.x) / 2, y: (left.y + right.y) / 2 };
  const forehead = point(landmarks, FOREHEAD, w, h);
  if (localOf(mid, forehead, theta).ly > 0) theta += Math.PI;
  return Math.atan2(Math.sin(theta), Math.cos(theta));
}

function buildRegions(landmarks, w, h) {
  const theta = faceAngleOf(landmarks, w, h);
  lastFaceAngle = theta;
  const rightEye = centroid(RIGHT_EYE, landmarks, w, h);
  const leftEye = centroid(LEFT_EYE, landmarks, w, h);
  const rightBrow = centroid(RIGHT_BROW, landmarks, w, h);
  const leftBrow = centroid(LEFT_BROW, landmarks, w, h);
  const mouth = centroid(OUTER_LIPS, landmarks, w, h);
  const nose = point(landmarks, NOSE_TIP, w, h);

  function eyeRegion(name, indices, center, browCenter) {
    const ext = extents(indices, landmarks, w, h, center, theta);
    const gap = faceUpGap(center, browCenter, theta);
    const cap = gap > 8 ? gap * 0.72 : 0;
    return {
      name,
      group: "eyes",
      center,
      radX: Math.min(w * 0.45, coverRadius(ext.maxX, EYE_X, 0)),
      radY: Math.min(h * 0.45, coverRadius(ext.maxY, EYE_Y, cap)),
      angle: theta,
      enabled: optEyes.checked,
    };
  }

  const mouthExt = extents(OUTER_LIPS, landmarks, w, h, mouth, theta);
  const noseGap = faceUpGap(mouth, nose, theta);
  const regions = [
    eyeRegion("rightEye", RIGHT_EYE, rightEye, rightBrow),
    eyeRegion("leftEye", LEFT_EYE, leftEye, leftBrow),
    {
      name: "mouth",
      group: "mouth",
      center: mouth,
      radX: Math.min(w * 0.48, coverRadius(mouthExt.maxX, MOUTH_X, 0)),
      radY: Math.min(h * 0.48, coverRadius(mouthExt.maxY, MOUTH_Y, noseGap > 8 ? noseGap * 0.82 : 0)),
      angle: theta,
      enabled: optMouth.checked,
    },
  ];

  function browRegion(name, indices, center, eyeCenter) {
    const ext = extents(indices, landmarks, w, h, center, theta);
    const dist = -faceUpGap(center, eyeCenter, theta);
    let radX = Math.max(8, ext.maxX * BROW_X);
    let radY = Math.max(ext.maxY * 2.4, radX * 0.28);
    if (dist > 8) radY = Math.min(radY, Math.max(ext.maxY * 1.5, dist * 0.4));
    return {
      name,
      group: "brows",
      center,
      radX: Math.min(w * 0.48, radX),
      radY: Math.min(h * 0.3, Math.max(8, radY)),
      angle: theta,
      enabled: optBrows.checked,
    };
  }

  regions.push(browRegion("rightBrow", RIGHT_BROW, rightBrow, rightEye));
  regions.push(browRegion("leftBrow", LEFT_BROW, leftBrow, leftEye));
  return regions;
}

const maskCache = new Map();

function ellipseMask(cw, ch, radX, radY) {
  const key = cw + "x" + ch + ":" + Math.round(radX) + ":" + Math.round(radY);
  const cached = maskCache.get(key);
  if (cached) return cached;
  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(cw, ch);
  const data = image.data;
  const cx = cw / 2;
  const cy = ch / 2;
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const nx = (x + 0.5 - cx) / radX;
      const ny = (y + 0.5 - cy) / radY;
      const r = Math.sqrt(nx * nx + ny * ny);
      let a = 0;
      if (r <= FEATHER_INNER) a = 1;
      else if (r < 1) {
        const t = (r - FEATHER_INNER) / (1 - FEATHER_INNER);
        const s = t * t * (3 - 2 * t);
        a = 1 - s;
      }
      const i = (y * cw + x) * 4;
      data[i] = 255;
      data[i + 1] = 255;
      data[i + 2] = 255;
      data[i + 3] = Math.round(a * 255);
    }
  }
  ctx.putImageData(image, 0, 0);
  maskCache.set(key, canvas);
  if (maskCache.size > 36) maskCache.delete(maskCache.keys().next().value);
  return canvas;
}

const patchPool = [];

function acquirePatch(w, h) {
  const canvas = patchPool.pop() || document.createElement("canvas");
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  ctx.clearRect(0, 0, w, h);
  return { canvas, ctx };
}

function flipRegion(targetCtx, source, center, radX, radY, theta, opts = {}) {
  const smoothing = opts.smoothing !== false;
  const margin = 2;
  const cw = Math.max(2, Math.ceil(radX * 2 + margin * 2));
  const ch = Math.max(2, Math.ceil(radY * 2 + margin * 2));
  const patch = acquirePatch(cw, ch);
  const octx = patch.ctx;
  octx.imageSmoothingEnabled = smoothing;
  octx.imageSmoothingQuality = "high";
  const cos = Math.cos(theta);
  const sin = Math.sin(theta);
  // Map source pixels into the patch, already mirrored through the region's center.
  octx.setTransform(
    cos,
    sin,
    sin,
    -cos,
    cw / 2 - cos * center.x - sin * center.y,
    ch / 2 - sin * center.x + cos * center.y
  );
  octx.drawImage(source, 0, 0);
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.globalCompositeOperation = "destination-in";
  octx.drawImage(ellipseMask(cw, ch, radX, radY), 0, 0);
  octx.globalCompositeOperation = "source-over";

  targetCtx.save();
  targetCtx.imageSmoothingEnabled = smoothing;
  targetCtx.imageSmoothingQuality = "high";
  targetCtx.translate(center.x, center.y);
  targetCtx.rotate(theta);
  targetCtx.drawImage(patch.canvas, -cw / 2, -ch / 2);
  targetCtx.restore();
  if (patchPool.length < 8) patchPool.push(patch.canvas);
}

function drawDebug(ctx, regions) {
  for (const region of regions) {
    if (!region.enabled) continue;
    ctx.save();
    ctx.translate(region.center.x, region.center.y);
    ctx.rotate(region.angle);
    ctx.strokeStyle = region.group === "eyes" ? "#3dff9a" : region.group === "mouth" ? "#ffd23d" : "#8eb6ff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(0, 0, region.radX, region.radY, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#ff2d2d";
    ctx.fillRect(region.center.x - 3, region.center.y - 3, 6, 6);
  }
}

function ensureCanvas(canvas, ctx, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha = 1;
  ctx.globalCompositeOperation = "source-over";
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
}

function fittedSize(width, height, maxEdge) {
  const scale = Math.min(1, maxEdge / Math.max(width, height));
  return {
    w: Math.max(2, Math.round(width * scale)),
    h: Math.max(2, Math.round(height * scale)),
  };
}

function smoothLandmarks(next) {
  if (!prevLandmarks || prevLandmarks.length !== next.length) {
    prevLandmarks = next.map((p) => ({ x: p.x, y: p.y, z: p.z }));
    return prevLandmarks;
  }
  const jump = Math.hypot(prevLandmarks[1].x - next[1].x, prevLandmarks[1].y - next[1].y);
  const alpha = jump > 0.12 ? 1 : 0.62;
  for (let i = 0; i < next.length; i++) {
    prevLandmarks[i].x += alpha * (next[i].x - prevLandmarks[i].x);
    prevLandmarks[i].y += alpha * (next[i].y - prevLandmarks[i].y);
  }
  return prevLandmarks;
}

function updateFaceStatus(found) {
  hasFace = found;
  if (!hasPicture) {
    pill.hidden = true;
    return;
  }
  if (!found) {
    pill.hidden = false;
    pill.textContent = "No face detected. Center your face in the frame.";
    setStatus("No face detected. Center your face in the frame.", "warn");
    return;
  }
  pill.hidden = true;
  if (!optEyes.checked && !optMouth.checked && !optBrows.checked) {
    setStatus("Face tracked. Turn on Eyes or Mouth to thatcherize.");
  } else {
    setStatus("Face tracked.");
  }
}

function paint(landmarks) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  ensureCanvas(resultCanvas, resultCtx, w, h);
  resultCtx.drawImage(sourceCanvas, 0, 0);
  lastUsedLandmarks = landmarks;
  revealPicture();
  if (landmarks && landmarks.length >= 478) {
    lastRegions = buildRegions(landmarks, w, h);
    const order = { brows: 0, eyes: 1, mouth: 2 };
    const active = lastRegions.filter((region) => region.enabled).sort((a, b) => order[a.group] - order[b.group]);
    for (const region of active) {
      flipRegion(resultCtx, sourceCanvas, region.center, region.radX, region.radY, region.angle);
    }
    if (debug) drawDebug(resultCtx, lastRegions);
    updateFaceStatus(true);
  } else {
    lastRegions = [];
    updateFaceStatus(false);
  }
  displayDirty = true;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function drawLabel(ctx, text, x, y, size) {
  ctx.save();
  ctx.font = "600 " + size + "px Outfit, Segoe UI, sans-serif";
  ctx.textBaseline = "middle";
  const padX = Math.round(size * 0.55);
  const h = Math.round(size * 1.65);
  const w = ctx.measureText(text).width + padX * 2;
  ctx.fillStyle = "rgba(12, 10, 8, 0.72)";
  roundRect(ctx, x, y, w, h, h / 2);
  ctx.fill();
  ctx.fillStyle = "#f6f1e8";
  ctx.fillText(text, x + padX, y + h / 2);
  ctx.restore();
}

function drawSpin(ctx, image, cx, cy, deg) {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate((deg * Math.PI) / 180);
  ctx.drawImage(image, -image.width / 2, -image.height / 2);
  ctx.restore();
}

function fitDisplay() {
  if (!view.width || !hasPicture) return;
  const style = getComputedStyle(stage);
  const padX = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
  const padY = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
  const headerH = document.querySelector("header").offsetHeight;
  const dockH = document.getElementById("dock").offsetHeight;
  const footerH = document.querySelector("footer").offsetHeight;
  const maxW = Math.max(160, window.innerWidth - padX);
  const maxH = Math.max(160, window.innerHeight - headerH - dockH - footerH - padY);
  const scale = Math.min(maxW / view.width, maxH / view.height);
  const cssW = Math.max(1, Math.floor(view.width * scale));
  const cssH = Math.max(1, Math.floor(view.height * scale));
  if (view.style.width !== cssW + "px") view.style.width = cssW + "px";
  if (view.style.height !== cssH + "px") view.style.height = cssH + "px";
}

function drawDisplay() {
  if (!hasPicture || !resultCanvas.width) return;
  const imgW = resultCanvas.width;
  const imgH = resultCanvas.height;
  const diag = Math.ceil(Math.hypot(imgW, imgH));
  const gap = sideOn ? 36 : 0;
  const viewW = diag * (sideOn ? 2 : 1) + gap;
  const viewH = diag;
  if (view.width !== viewW || view.height !== viewH) {
    view.width = viewW;
    view.height = viewH;
  }
  viewCtx.setTransform(1, 0, 0, 1, 0, 0);
  viewCtx.imageSmoothingEnabled = true;
  viewCtx.imageSmoothingQuality = "high";
  viewCtx.fillStyle = "#100e0c";
  viewCtx.fillRect(0, 0, viewW, viewH);
  if (sideOn) {
    drawSpin(viewCtx, sourceCanvas, diag / 2, diag / 2, angle);
    drawSpin(viewCtx, resultCanvas, diag + gap + diag / 2, diag / 2, angle);
    const size = Math.round(Math.min(54, Math.max(28, diag * 0.038)));
    drawLabel(viewCtx, "Original", 24, 24, size);
    drawLabel(viewCtx, "Thatcherized", diag + gap + 24, 24, size);
  } else {
    drawSpin(viewCtx, resultCanvas, diag / 2, diag / 2, angle);
  }
  fitDisplay();
}

function nextTs() {
  let t = performance.now();
  if (t <= lastTs) t = lastTs + 1;
  lastTs = t;
  return t;
}

async function ensureMode(mode) {
  if (!landmarker) throw new Error("Face tracker is not ready");
  if (runningMode === mode) return modePromise;
  runningMode = mode;
  modePromise = landmarker.setOptions({ runningMode: mode });
  try {
    await modePromise;
  } catch (err) {
    runningMode = mode === "VIDEO" ? "IMAGE" : "VIDEO";
    throw err;
  }
}

async function createLandmarker(delegate) {
  const files = await FilesetResolver.forVisionTasks(VISION_CDN + "/wasm");
  return FaceLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath: MODEL_URL,
      delegate,
    },
    runningMode: "IMAGE",
    numFaces: 1,
  });
}

function readLandmarks(result) {
  const faces = result && result.faceLandmarks;
  if (!faces || !faces.length) return null;
  return faces[0];
}

async function processStill(source, maxEdge) {
  const sw = source.naturalWidth || source.videoWidth || source.width;
  const sh = source.naturalHeight || source.videoHeight || source.height;
  const size = fittedSize(sw, sh, maxEdge);
  ensureCanvas(sourceCanvas, sourceCtx, size.w, size.h);
  sourceCtx.clearRect(0, 0, size.w, size.h);
  sourceCtx.drawImage(source, 0, 0, size.w, size.h);
  await ensureMode("IMAGE");
  const result = landmarker.detect(sourceCanvas);
  prevLandmarks = null;
  paint(readLandmarks(result));
  drawDisplay();
}

function processVideoFrame() {
  const vw = cam.videoWidth;
  const vh = cam.videoHeight;
  if (!vw || !vh) return;
  const size = fittedSize(vw, vh, 960);
  ensureCanvas(sourceCanvas, sourceCtx, size.w, size.h);
  sourceCtx.clearRect(0, 0, size.w, size.h);
  sourceCtx.save();
  sourceCtx.translate(size.w, 0);
  sourceCtx.scale(-1, 1);
  sourceCtx.drawImage(cam, 0, 0, size.w, size.h);
  sourceCtx.restore();
  const result = landmarker.detectForVideo(sourceCanvas, nextTs());
  const raw = readLandmarks(result);
  let landmarks = null;
  if (!raw) {
    missed += 1;
    if (missed <= 4 && prevLandmarks) landmarks = prevLandmarks;
    if (missed > 8) prevLandmarks = null;
  } else {
    missed = 0;
    landmarks = smoothLandmarks(raw);
  }
  paint(landmarks);
}

function stopCamera() {
  cameraOn = false;
  if (cameraStream) {
    for (const track of cameraStream.getTracks()) track.stop();
    cameraStream = null;
  }
  cam.srcObject = null;
}

function cameraErrorMessage(err) {
  const name = err && err.name;
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return "Camera permission was blocked. Upload a photo instead.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No camera was found. Upload a photo instead.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "The camera is busy in another app. Upload a photo instead.";
  }
  return "The camera could not start. Upload a photo instead.";
}

function fallbackUpload(message) {
  stopCamera();
  setUiMode("upload");
  setStatus(message, "warn");
  if (!hasPicture) {
    showCard({
      kicker: "Camera unavailable",
      title: "Use a photo instead",
      body: message,
      actions: true,
    });
  }
}

async function startCamera() {
  const my = ++token;
  stopCamera();
  setStatus("Starting the camera...");
  setUiMode("camera");
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: "user",
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
  });
  if (my !== token) {
    for (const track of stream.getTracks()) track.stop();
    return;
  }
  cameraStream = stream;
  cam.srcObject = stream;
  await cam.play();
  await ensureMode("VIDEO");
  if (my !== token) {
    stopCamera();
    return;
  }
  cameraOn = true;
  missed = 0;
  prevLandmarks = null;
  setStatus("Looking for a face...");
}

async function onStartCamera() {
  if (cameraStarting || cameraOn) return;
  if (!window.isSecureContext) {
    fallbackUpload("Camera needs a secure page. Upload a photo instead.");
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    fallbackUpload("This browser has no camera. Upload a photo instead.");
    return;
  }
  if (!landmarker) {
    setStatus("Still loading the face tracker. Try again in a moment.", "warn");
    return;
  }
  cameraStarting = true;
  try {
    await startCamera();
  } catch (err) {
    console.error(err);
    fallbackUpload(cameraErrorMessage(err));
  } finally {
    cameraStarting = false;
  }
}

async function loadBitmap(source) {
  const my = ++token;
  stopCamera();
  setUiMode("upload");
  setStatus("Reading the photo...");
  await ensureMode("IMAGE");
  if (my !== token) return;
  if (source.close) {
    await processStill(source, 1280);
    source.close();
  } else {
    await processStill(source, 1280);
  }
  if (my !== token) return;
  setUiMode("upload");
}

async function loadFile(file) {
  if (!file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setStatus("That file is not an image. Try a JPEG or PNG.", "warn");
    return;
  }
  if (!landmarker) {
    queuedFile = file;
    setStatus("Still loading the face tracker...");
    return;
  }
  try {
    let bitmap = null;
    if (typeof createImageBitmap === "function") {
      try {
        bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
      } catch (err) {
        bitmap = null;
      }
    }
    if (bitmap) {
      await loadBitmap(bitmap);
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      await loadBitmap(image);
    } finally {
      URL.revokeObjectURL(url);
    }
  } catch (err) {
    console.error(err);
    setStatus("Could not read that image. Try a JPEG or PNG.", "warn");
  }
}

async function loadSample() {
  if (!landmarker) return;
  setStatus("Loading the sample portrait...");
  const image = new Image();
  image.src = "assets/sample-face.jpg";
  await image.decode();
  await loadBitmap(image);
}

function onFeatureChange() {
  if (!hasPicture) return;
  paint(lastUsedLandmarks);
  drawDisplay();
}

function loop(now) {
  requestAnimationFrame(loop);
  if (animating) stepAnim(now);
  if (cameraOn && landmarker && runningMode === "VIDEO" && !busy && now - lastProc >= interval && cam.readyState >= 2) {
    busy = true;
    const started = performance.now();
    try {
      processVideoFrame();
    } catch (err) {
      console.error(err);
      setStatus("The camera frame could not be read. You can upload a photo instead.", "warn");
    } finally {
      const dt = performance.now() - started;
      if (dt > 50) interval = Math.min(120, interval + 6);
      else if (dt < 26) interval = Math.max(32, interval - 2);
      lastProc = performance.now();
      busy = false;
    }
  }
  if (displayDirty) {
    displayDirty = false;
    drawDisplay();
  }
}

function wireUi() {
  modeCamera.addEventListener("click", () => {
    setUiMode("camera");
    if (!cameraOn) onStartCamera();
  });
  modeUpload.addEventListener("click", () => {
    setUiMode("upload");
    stopCamera();
    if (!hasPicture) {
      showCard({
        kicker: "Upload",
        title: "Choose a frontal photo",
        body: "Drop a picture on the page, or pick a file. It stays on this device.",
        actions: true,
      });
    } else {
      setStatus("Camera off. Drop a photo, or choose a file.");
    }
  });
  $("startCamera").addEventListener("click", onStartCamera);
  $("choosePhoto").addEventListener("click", () => fileInput.click());
  $("useSample").addEventListener("click", () => {
    loadSample().catch((err) => {
      console.error(err);
      setStatus("The sample portrait could not be loaded.", "warn");
    });
  });
  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    fileInput.value = "";
    if (file) loadFile(file);
  });
  optEyes.addEventListener("change", onFeatureChange);
  optMouth.addEventListener("change", onFeatureChange);
  optBrows.addEventListener("change", onFeatureChange);
  angleSlider.addEventListener("input", () => setAngle(Number(angleSlider.value), { fromUser: true }));
  btnUpright.addEventListener("click", () => setAngle(0, { fromUser: true }));
  btnDown.addEventListener("click", () => setAngle(180, { fromUser: true }));
  btnAnim.addEventListener("click", toggleAnim);
  btnSide.addEventListener("click", () => {
    sideOn = !sideOn;
    btnSide.setAttribute("aria-pressed", sideOn ? "true" : "false");
    btnSide.classList.toggle("is-on", sideOn);
    refreshAngleUi();
    displayDirty = true;
  });
  document.addEventListener("keydown", (event) => {
    const tag = document.activeElement && document.activeElement.tagName;
    if ((event.key === "ArrowLeft" || event.key === "ArrowRight") && tag !== "INPUT") {
      event.preventDefault();
      setAngle(angle + (event.key === "ArrowLeft" ? -2 : 2), { fromUser: true });
    }
    if (event.key === " " && tag !== "BUTTON" && tag !== "INPUT") {
      event.preventDefault();
      toggleAnim();
    }
  });
  window.addEventListener("dragover", (event) => {
    event.preventDefault();
  });
  window.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.hidden = true;
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) loadFile(file);
  });
  stage.addEventListener("dragenter", (event) => {
    event.preventDefault();
    drop.hidden = false;
  });
  stage.addEventListener("dragleave", (event) => {
    if (!stage.contains(event.relatedTarget)) drop.hidden = true;
  });
  window.addEventListener("pagehide", stopCamera);
  new ResizeObserver(() => {
    displayDirty = true;
  }).observe(stage);
  document.fonts.ready.then(() => {
    displayDirty = true;
  });
}

function sampleImage(image, w, h, x, y) {
  const x0 = Math.max(0, Math.min(w - 1, Math.floor(x)));
  const y0 = Math.max(0, Math.min(h - 1, Math.floor(y)));
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = x - x0;
  const ty = y - y0;
  const at = (px, py) => {
    const i = (py * w + px) * 4;
    return [image.data[i], image.data[i + 1], image.data[i + 2]];
  };
  const a = at(x0, y0);
  const b = at(x1, y0);
  const c = at(x0, y1);
  const d = at(x1, y1);
  return [0, 1, 2].map(
    (k) => a[k] * (1 - tx) * (1 - ty) + b[k] * tx * (1 - ty) + c[k] * (1 - tx) * ty + d[k] * tx * ty
  );
}

function colorDist(a, b) {
  return Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) + Math.abs(a[2] - b[2]);
}

function verifyGeometry() {
  const cases = [];
  const specs = [
    { name: "axis", angle: 0, center: { x: 160, y: 210 }, points: [[0, 0], [22, 0], [0, 18], [-16, 12]] },
    { name: "tilt", angle: 0.45, center: { x: 180, y: 150 }, points: [[0, 0], [20, 0], [0, 16], [10, -12]] },
    { name: "steep", angle: 1.15, center: { x: 140, y: 240 }, points: [[0, 0], [0, 20], [-18, 8]] },
    { name: "turned", angle: -0.8, center: { x: 210, y: 190 }, points: [[0, 0], [14, 10], [-12, -16]] },
  ];
  function runCase(name, center, theta, lx, ly, flipCenter) {
    const src = document.createElement("canvas");
    src.width = 420;
    src.height = 420;
    const sctx = src.getContext("2d");
    sctx.fillStyle = "#101010";
    sctx.fillRect(0, 0, 420, 420);
    const at = localToWorld(center, theta, lx, ly);
    sctx.fillStyle = "#ff2a2a";
    sctx.beginPath();
    sctx.arc(at.x, at.y, 3.2, 0, Math.PI * 2);
    sctx.fill();
    const dst = document.createElement("canvas");
    dst.width = 420;
    dst.height = 420;
    const dctx = dst.getContext("2d");
    dctx.drawImage(src, 0, 0);
    flipRegion(dctx, src, flipCenter, 78, 48, theta, { smoothing: false });
    const data = dctx.getImageData(0, 0, 420, 420).data;
    let sx = 0;
    let sy = 0;
    let n = 0;
    for (let y = 0; y < 420; y++) {
      for (let x = 0; x < 420; x++) {
        const i = (y * 420 + x) * 4;
        if (data[i] > 180 && data[i + 1] < 80 && data[i + 2] < 80) {
          sx += x + 0.5;
          sy += y + 0.5;
          n += 1;
        }
      }
    }
    const found = n ? { x: sx / n, y: sy / n, n } : null;
    const expect = localToWorld(center, theta, lx, -ly);
    const err = found ? Math.hypot(found.x - expect.x, found.y - expect.y) : 999;
    cases.push({ name, lx, ly, err, n, found, expect });
  }
  for (const spec of specs) {
    for (const [lx, ly] of spec.points) runCase(spec.name, spec.center, spec.angle, lx, ly, spec.center);
  }
  runCase("negative-control", { x: 160, y: 210 }, 0, 0, 0, { x: 160, y: 188 });
  const real = cases.filter((item) => item.name !== "negative-control");
  const negative = cases.find((item) => item.name === "negative-control");
  const maxError = Math.max(...real.map((item) => item.err));
  return {
    ok: maxError <= 2.25 && negative && negative.err >= 10,
    maxError,
    negativeError: negative ? negative.err : null,
    cases,
  };
}

function measureFace() {
  if (!lastRegions.length || !sourceCanvas.width) return { hasFace: false, regions: [] };
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const source = sourceCtx.getImageData(0, 0, w, h);
  const result = resultCtx.getImageData(0, 0, w, h);
  const regions = lastRegions.filter((region) => region.enabled).map((region) => {
    let sx = 0;
    let sy = 0;
    let n = 0;
    const pad = Math.ceil(Math.hypot(region.radX, region.radY));
    const x0 = Math.max(0, Math.floor(region.center.x - pad));
    const y0 = Math.max(0, Math.floor(region.center.y - pad));
    const x1 = Math.min(w - 1, Math.ceil(region.center.x + pad));
    const y1 = Math.min(h - 1, Math.ceil(region.center.y + pad));
    let match = 0;
    let identity = 0;
    let samples = 0;
    const offsets = [-0.32, -0.12, 0.12, 0.32];
    for (const oy of offsets) {
      for (const ox of [-0.28, 0, 0.28]) {
        const localX = ox * region.radX;
        const localY = oy * region.radY;
        const here = localToWorld(region.center, region.angle, localX, localY);
        const there = localToWorld(region.center, region.angle, localX, -localY);
        const got = sampleImage(result, w, h, here.x, here.y);
        const expect = sampleImage(source, w, h, there.x, there.y);
        const same = sampleImage(source, w, h, here.x, here.y);
        match += colorDist(got, expect);
        identity += colorDist(got, same);
        samples += 1;
      }
    }
    for (let y = y0; y <= y1; y += 2) {
      for (let x = x0; x <= x1; x += 2) {
        const local = localOf(region.center, { x, y }, region.angle);
        const rr = (local.lx / region.radX) ** 2 + (local.ly / region.radY) ** 2;
        if (rr > 0.9) continue;
        const i = (y * w + x) * 4;
        const dr = Math.abs(source.data[i] - result.data[i]) + Math.abs(source.data[i + 1] - result.data[i + 1]) + Math.abs(source.data[i + 2] - result.data[i + 2]);
        if (dr < 30) continue;
        sx += x;
        sy += y;
        n += 1;
      }
    }
    const diff = n ? { x: sx / n, y: sy / n } : null;
    return {
      name: region.name,
      center: region.center,
      radX: region.radX,
      radY: region.radY,
      diffDelta: diff ? Math.hypot(diff.x - region.center.x, diff.y - region.center.y) : null,
      diffN: n,
      matchMean: match / samples,
      identityMean: identity / samples,
    };
  });
  return { hasFace: true, faceAngle: lastFaceAngle, regions };
}

window.__thatcher = {
  started: true,
  ready: () => Boolean(landmarker),
  verifyGeometry,
  measureFace,
  getState: () => ({
    angle,
    hasFace,
    hasPicture,
    animating,
    side: sideOn,
    status: statusEl.textContent,
    mode: uiMode,
    regions: lastRegions.map((region) => ({
      name: region.name,
      enabled: region.enabled,
      center: region.center,
      radX: region.radX,
      radY: region.radY,
    })),
  }),
  setAngle: (deg) => setAngle(deg, { fromUser: true }),
  setAnimMs: (ms) => {
    animMs = ms;
  },
  startAnim: () => {
    if (!animating) toggleAnim();
  },
  setSide: (on) => {
    sideOn = Boolean(on);
    btnSide.setAttribute("aria-pressed", sideOn ? "true" : "false");
    btnSide.classList.toggle("is-on", sideOn);
    refreshAngleUi();
    displayDirty = true;
    drawDisplay();
  },
  setDebug: (on) => {
    debug = Boolean(on);
    if (hasPicture) {
      paint(lastUsedLandmarks);
      drawDisplay();
    }
  },
  loadSample: () => loadSample(),
};

async function boot() {
  wireUi();
  requestAnimationFrame(loop);
  refreshAngleUi();
  showCard({
    kicker: "Loading face tracker",
    title: "Preparing the illusion",
    body: "The first visit downloads the face model. This usually takes a few seconds.",
    loading: true,
  });
  setStatus("Loading the face tracker...");
  try {
    if (!forceCpu) {
      try {
        landmarker = await createLandmarker("GPU");
      } catch (err) {
        console.warn("GPU delegate failed, using CPU", err);
        landmarker = await createLandmarker("CPU");
      }
    } else {
      landmarker = await createLandmarker("CPU");
    }
  } catch (err) {
    console.error(err);
    showCard({
      kicker: "Could not start",
      title: "The face tracker did not load",
      body: "Check the network connection, then refresh the page.",
    });
    setStatus("The face tracker failed to load. Check your connection and refresh.", "warn");
    return;
  }
  runningMode = "IMAGE";
  showCard({
    kicker: "Ready",
    title: "Show the class a face",
    body: "Start the camera, upload a photo, or use the sample portrait.",
    actions: true,
  });
  setStatus("Ready. Start the camera or upload a photo.");
  if (queuedFile) {
    const file = queuedFile;
    queuedFile = null;
    await loadFile(file);
  } else if (params.has("sample")) {
    await loadSample();
  }
}

boot().catch((err) => {
  console.error(err);
  showCard({
    kicker: "Could not start",
    title: "The face tracker did not load",
    body: "Check the network connection, then refresh the page.",
  });
  setStatus("The face tracker failed to load. Check your connection and refresh.", "warn");
});
