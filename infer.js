import { loadLiteRt, loadAndCompile, Tensor } from 'https://cdn.jsdelivr.net/npm/@litertjs/core/+esm';
import { decodeDetections } from './postprocess.js';
const INPUT_SIZE = 320, OUTPUT_LENGTH = 19206 * 94, DEFAULT_MODEL_URL = './efficientdet_int8.tflite';
const $ = (id) => document.getElementById(id);
const video = $('video'), photo = $('photo'), overlay = $('overlay'), stage = $('stage');
const startButton = $('startButton'), toggleButton = $('toggleButton'), photoButton = $('photoButton'), photoInput = $('photoInput'), modelInput = $('modelInput');
const thresholdInput = $('threshold'), thresholdValue = $('thresholdValue'), latency = $('latency'), fps = $('fps');
const modelDot = $('modelDot'), modelStatus = $('modelStatus'), modeBadge = $('modeBadge'), stageMessage = $('stageMessage');
const warning = $('httpsWarning'), message = $('message'), ctx = overlay.getContext('2d'), workCanvas = document.createElement('canvas');
workCanvas.width = workCanvas.height = INPUT_SIZE; const workCtx = workCanvas.getContext('2d', { willReadFrequently: true }), hasMediaDevices = Boolean(navigator.mediaDevices?.getUserMedia);
let model = null, modelLoading = false, liteRtReady = null, stream = null, cameraReady = false, cameraSwitching = false, cameraProblem = '', messageKind = '';
let facingMode = 'environment', cameraRequest = 0, liveRunning = false, rafId = 0, runToken = 0, pendingPhoto = false;
let inferenceBusy = false, photoActive = false, photoReady = false, photoUrl = '', photoLoadId = 0, displayed = [], lastLiveDone = 0, smoothedFps = 0;
function setModelStatus(kind, text) { modelDot.className = `status-dot ${kind}`; modelStatus.textContent = text; }
function showMessage(text, isError = false, kind = 'info') { message.textContent = text; message.classList.toggle('error', isError); message.hidden = false; messageKind = kind; }
function hideMessage() { message.hidden = true; messageKind = ''; }
function updateModeUi() {
  modeBadge.textContent = photoActive ? 'Test photo' : modelLoading ? 'Loading model…' : !model ? 'No model' : !hasMediaDevices ? 'Camera unavailable' : cameraSwitching ? 'Switching camera…' : cameraReady ? 'Live camera' : 'Camera starting…';
  stageMessage.hidden = photoActive || cameraReady;
  stageMessage.textContent = modelLoading ? 'Loading model…' : !model ? 'Load a .tflite model to start.' : !hasMediaDevices ? 'Camera requires HTTPS — choose Test Photo below.' : cameraProblem || (cameraSwitching ? 'Switching camera…' : 'Starting camera…');
  startButton.textContent = liveRunning ? 'Pause Live Detection' : 'Start Live Detection';
  startButton.disabled = !liveRunning && !(model && cameraReady);
  toggleButton.disabled = !model || !hasMediaDevices || cameraSwitching;
  photoInput.disabled = !model; photoButton.classList.toggle('disabled', !model);
}
function drawOverlay() {
  const width = stage.clientWidth, height = stage.clientHeight, dpr = Math.min(window.devicePixelRatio || 1, 2);
  const pw = Math.max(1, Math.round(width * dpr)), ph = Math.max(1, Math.round(height * dpr));
  if (overlay.width !== pw || overlay.height !== ph) { overlay.width = pw; overlay.height = ph; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, width, height);
  const mediaWidth = photoActive ? photo.naturalWidth : video.videoWidth, mediaHeight = photoActive ? photo.naturalHeight : video.videoHeight;
  if (!displayed.length || !mediaWidth || !mediaHeight) return;
  const scale = Math.min(width / mediaWidth, height / mediaHeight), viewWidth = mediaWidth * scale, viewHeight = mediaHeight * scale;
  const offsetX = (width - viewWidth) / 2, offsetY = (height - viewHeight) / 2;
  ctx.lineJoin = 'round'; ctx.font = '600 13px Arial, Helvetica, sans-serif';
  for (const { box, label, score } of displayed) {
    const x = offsetX + box[1] * viewWidth, y = offsetY + box[0] * viewHeight, w = (box[3] - box[1]) * viewWidth, h = (box[2] - box[0]) * viewHeight;
    ctx.lineWidth = 3; ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)'; ctx.strokeRect(x, y, w, h);
    ctx.lineWidth = 2; ctx.strokeStyle = '#3070b3'; ctx.strokeRect(x, y, w, h);
    const text = `${label} ${Math.round(score * 100)}%`, textWidth = ctx.measureText(text).width, labelHeight = 22, pad = 6;
    const labelY = y >= labelHeight ? y - labelHeight : y, labelX = Math.min(Math.max(4, x), Math.max(4, width - textWidth - pad * 2 - 4));
    ctx.fillStyle = '#005293'; ctx.fillRect(labelX, labelY, textWidth + pad * 2, labelHeight);
    ctx.fillStyle = '#ffffff'; ctx.textBaseline = 'middle'; ctx.fillText(text, labelX + pad, labelY + labelHeight / 2 + 0.5);
  }
}
function clearOverlay() { displayed = []; drawOverlay(); }
function inputBytes(media) {
  workCtx.drawImage(media, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const rgba = workCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data, rgb = new Uint8Array(INPUT_SIZE * INPUT_SIZE * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) { rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; }
  return rgb;
}
async function infer(media) {
  if (!model) throw new Error('Model is still loading.');
  const started = performance.now(), input = new Tensor(inputBytes(media), [1, INPUT_SIZE, INPUT_SIZE, 3]);
  let outputs = null;
  try {
    outputs = await model.run(input);
    const raw = typeof outputs[0].toTypedArray === 'function' ? outputs[0].toTypedArray() : await outputs[0].data();
    if (raw.length !== OUTPUT_LENGTH) throw new Error(`Unexpected output size: ${raw.length}.`);
    const detections = decodeDetections(raw, Number(thresholdInput.value));
    latency.textContent = `Inference: ${Math.round(performance.now() - started)} ms`;
    return detections;
  } finally { input.delete(); if (outputs) for (const tensor of outputs) tensor.delete(); }
}
function requestLiveFrame() {
  if (!liveRunning || photoActive || rafId) return;
  rafId = setTimeout(() => {
    rafId = 0;
    if (!liveRunning || photoActive || inferenceBusy || !model || !cameraReady || video.readyState < 2) return;
    runInference(video, false);
  }, 80);
}
const requestPhoto = () => { if (photoActive && photoReady) runInference(photo, true); };
async function runInference(media, isPhoto) {
  if (!model || inferenceBusy) { if (isPhoto) pendingPhoto = true; return; }
  const token = runToken; inferenceBusy = true; pendingPhoto = false;
  try {
    const detections = await infer(media);
    if (token === runToken && (isPhoto ? photoActive : liveRunning && !photoActive)) {
      displayed = detections; drawOverlay();
      if (!isPhoto) {
        const now = performance.now(), instant = lastLiveDone ? 1000 / (now - lastLiveDone) : 0;
        if (instant) { smoothedFps = smoothedFps ? smoothedFps * 0.8 + instant * 0.2 : instant; fps.textContent = `FPS: ${smoothedFps.toFixed(1)}`; }
        lastLiveDone = now;
      }
    }
  } catch (error) {
    console.error(isPhoto ? 'Photo inference failed' : 'Live inference failed', error);
    if (!isPhoto) stopLiveLoop(); showMessage(`${isPhoto ? 'Photo' : 'Inference'} failed: ${error.message}`, true);
  } finally {
    inferenceBusy = false;
    if (pendingPhoto && photoActive) { pendingPhoto = false; requestPhoto(); }
    else if (liveRunning && cameraReady && !photoActive) requestLiveFrame();
  }
}
function stopLiveLoop() {
  liveRunning = false; if (rafId) clearTimeout(rafId); rafId = 0; runToken += 1;
  lastLiveDone = 0; smoothedFps = 0; fps.textContent = 'FPS: —'; updateModeUi();
}
function startLiveLoop() {
  if (!model || !cameraReady) return;
  photoActive = false; photoReady = false; photo.hidden = true; pendingPhoto = false; runToken += 1; liveRunning = true;
  lastLiveDone = 0; smoothedFps = 0; fps.textContent = 'FPS: —'; clearOverlay(); hideMessage(); updateModeUi(); requestLiveFrame();
}
function stopStream() { if (stream) stream.getTracks().forEach((track) => track.stop()); stream = null; video.srcObject = null; cameraReady = false; }
async function startCamera(facing) {
  if (!hasMediaDevices) return;
  const request = ++cameraRequest; cameraSwitching = true; cameraProblem = ''; stopStream(); runToken += 1;
  if (!photoActive) clearOverlay(); updateModeUi();
  try {
    const newStream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: facing } } });
    if (request !== cameraRequest) { newStream.getTracks().forEach((track) => track.stop()); return; }
    stream = newStream; video.srcObject = newStream; await video.play(); cameraReady = video.readyState >= 2 && video.videoWidth > 0;
    if (messageKind === 'camera') hideMessage(); requestLiveFrame();
  } catch (error) {
    if (request !== cameraRequest) return; console.error('Camera start failed', error); stopStream();
    cameraProblem = 'Camera unavailable — check permission or choose Test Photo.'; if (liveRunning) stopLiveLoop();
    showMessage(`Could not access the camera: ${error.message}`, true, 'camera');
  } finally { if (request === cameraRequest) { cameraSwitching = false; updateModeUi(); } }
}
function ensureLiteRt() {
  if (!liteRtReady) liteRtReady = loadLiteRt('https://cdn.jsdelivr.net/npm/@litertjs/core/wasm/');
  return liteRtReady;
}
async function compileModelBytes(bytes, label) {
  modelLoading = true; setModelStatus('loading', 'Model: Loading…'); updateModeUi();
  try {
    await ensureLiteRt();
    const nextModel = await loadAndCompile(new Uint8Array(bytes), { accelerator: 'wasm' });
    const prev = model; model = nextModel; prev?.delete?.();
    if (messageKind === 'model') hideMessage();
    setModelStatus('ready', `Model: ${label}`);
    if (photoActive && photoReady) requestPhoto();
    else if (hasMediaDevices && !stream && !cameraSwitching) startCamera(facingMode);
  } finally { modelLoading = false; updateModeUi(); }
}
async function loadDefaultModel() {
  modelLoading = true; setModelStatus('loading', 'Model: Checking…'); updateModeUi();
  try {
    const response = await fetch(DEFAULT_MODEL_URL);
    if (response.status === 404) {
      modelLoading = false; setModelStatus('', 'Model: Not loaded'); updateModeUi();
      return;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await compileModelBytes(await response.arrayBuffer(), 'Ready');
  } catch (error) {
    modelLoading = false;
    console.error('Model loading failed', error); setModelStatus('error', 'Model: Failed');
    showMessage(`Could not load the model: ${error.message}`, true, 'model');
    updateModeUi();
  }
}
modelInput.addEventListener('change', async (event) => {
  const file = event.target.files?.[0]; event.target.value = '';
  if (!file) return;
  stopLiveLoop(); clearOverlay();
  try {
    await compileModelBytes(await file.arrayBuffer(), file.name);
  } catch (error) {
    console.error('Custom model loading failed', error);
    setModelStatus(model ? 'ready' : 'error', model ? 'Model: Ready' : 'Model: Failed');
    showMessage(`Could not load ${file.name}: ${error.message}`, true, 'model');
    updateModeUi();
  }
});
startButton.addEventListener('click', () => { if (liveRunning) stopLiveLoop(); else startLiveLoop(); });
const toggleCamera = () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment'; if (photoActive) { photoActive = false; photoReady = false; pendingPhoto = false; photo.hidden = true; runToken += 1; clearOverlay(); } startCamera(facingMode);
};
toggleButton.addEventListener('click', toggleCamera);
photoInput.addEventListener('change', (event) => {
  const file = event.target.files?.[0]; event.target.value = '';
  if (!file) return; if (file.type && !file.type.startsWith('image/')) { showMessage('Please choose an image file.', true); return; }
  stopLiveLoop(); if (photoUrl) URL.revokeObjectURL(photoUrl); photoUrl = URL.createObjectURL(file); const loadId = ++photoLoadId;
  photoActive = true; photoReady = false; pendingPhoto = false; photo.hidden = false; runToken += 1; clearOverlay(); hideMessage(); updateModeUi();
  photo.onload = () => { if (loadId === photoLoadId) { photoReady = true; drawOverlay(); requestPhoto(); } };
  photo.onerror = () => {
    if (loadId !== photoLoadId) return; photoActive = false; photoReady = false; photo.hidden = true; showMessage('Could not read that image. Please choose another file.', true); updateModeUi();
  };
  photo.src = photoUrl;
});
thresholdInput.addEventListener('input', () => {
  thresholdValue.textContent = Number(thresholdInput.value).toFixed(2); if (photoActive && photoReady) { runToken += 1; requestPhoto(); }
});
video.addEventListener('loadedmetadata', () => { if (stream) { cameraReady = video.videoWidth > 0; updateModeUi(); requestLiveFrame(); } });
window.addEventListener('resize', drawOverlay);
window.addEventListener('beforeunload', () => { stopLiveLoop(); stopStream(); if (photoUrl) URL.revokeObjectURL(photoUrl); });
if (!hasMediaDevices) warning.hidden = false;
loadDefaultModel();
