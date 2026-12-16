const INPUT_SIZE = 320;
const NUM_CLASSES = 90;
const BOX_VALUES = 4;
const VALUES_PER_ANCHOR = BOX_VALUES + NUM_CLASSES;
const ANCHOR_SCALE = 3;
const PYRAMID = [
  { stride: 8, cells: 40 },
  { stride: 16, cells: 20 },
  { stride: 32, cells: 10 },
  { stride: 64, cells: 5 },
  { stride: 128, cells: 3 },
];
const SCALES = [0, 1, 2].map((i) => 2 ** (i / 3));
const ASPECT_RATIOS = [1, 2, 0.5];

// COCO-90 order: the ten unused category IDs are empty strings.
const COCO_90_LABELS = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
  'traffic light', 'fire hydrant', '', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
  'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', '', 'backpack',
  'umbrella', '', '', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard',
  'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
  'tennis racket', 'bottle', '', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
  'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
  'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', '', 'dining table', '', '',
  'toilet', '', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
  'oven', 'toaster', 'sink', 'refrigerator', '', 'book', 'clock', 'vase', 'scissors',
  'teddy bear', 'hair drier', 'toothbrush',
];

function buildAnchors() {
  const anchors = [];
  for (const { stride, cells } of PYRAMID) {
    for (let y = 0; y < cells; y += 1) {
      const cy = ((y + 0.5) * stride) / INPUT_SIZE;
      for (let x = 0; x < cells; x += 1) {
        const cx = ((x + 0.5) * stride) / INPUT_SIZE;
        for (const scale of SCALES) {
          const base = (ANCHOR_SCALE * stride * scale) / INPUT_SIZE;
          for (const ratio of ASPECT_RATIOS) {
            anchors.push({
              cx,
              cy,
              w: base * Math.sqrt(ratio),
              h: base / Math.sqrt(ratio),
            });
          }
        }
      }
    }
  }
  return anchors;
}

const ANCHORS = buildAnchors();

function clamp01(value) {
  return Math.min(1, Math.max(0, value));
}

function iou(a, b) {
  const top = Math.max(a[0], b[0]);
  const left = Math.max(a[1], b[1]);
  const bottom = Math.min(a[2], b[2]);
  const right = Math.min(a[3], b[3]);
  const intersection = Math.max(0, bottom - top) * Math.max(0, right - left);
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return intersection / (areaA + areaB - intersection || 1);
}

function decodeBox(raw, base, anchor) {
  const dy = raw[base];
  const dx = raw[base + 1];
  const dh = raw[base + 2];
  const dw = raw[base + 3];
  const cy = anchor.cy + dy * anchor.h;
  const cx = anchor.cx + dx * anchor.w;
  const h = anchor.h * Math.exp(dh);
  const w = anchor.w * Math.exp(dw);
  return [clamp01(cy - h / 2), clamp01(cx - w / 2), clamp01(cy + h / 2), clamp01(cx + w / 2)];
}

function decodeDetections(rawOutput, scoreThreshold = 0.35, iouThreshold = 0.5, maxDetections = 20) {
  const expectedLength = ANCHORS.length * VALUES_PER_ANCHOR;
  if (rawOutput.length !== expectedLength) {
    throw new RangeError(`Expected ${expectedLength} values, received ${rawOutput.length}.`);
  }
  if (maxDetections <= 0) return [];

  const byClass = Array.from({ length: NUM_CLASSES }, () => []);
  for (let i = 0; i < ANCHORS.length; i += 1) {
    const base = i * VALUES_PER_ANCHOR;
    let classId = -1;
    let score = -Infinity;
    for (let c = 0; c < NUM_CLASSES; c += 1) {
      const candidateScore = rawOutput[base + BOX_VALUES + c];
      if (candidateScore > score) {
        score = candidateScore;
        classId = c;
      }
    }
    const label = COCO_90_LABELS[classId];
    if (score < scoreThreshold || !label) continue;

    const box = decodeBox(rawOutput, base, ANCHORS[i]);
    if (box[2] > box[0] && box[3] > box[1]) {
      byClass[classId].push({ box, score, classId, label });
    }
  }

  const detections = [];
  for (const candidates of byClass) {
    candidates.sort((a, b) => b.score - a.score);
    const kept = [];
    for (const candidate of candidates) {
      if (kept.every((other) => iou(candidate.box, other.box) <= iouThreshold)) {
        kept.push(candidate);
        if (kept.length >= maxDetections) break;
      }
    }
    detections.push(...kept);
  }

  detections.sort((a, b) => b.score - a.score);
  return detections.slice(0, maxDetections);
}

export { decodeDetections, COCO_90_LABELS };
