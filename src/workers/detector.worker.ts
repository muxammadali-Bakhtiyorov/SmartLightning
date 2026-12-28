import * as ort from 'onnxruntime-web/wasm';

ort.env.logLevel = 'error';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.simd = true;
// Unlock multi-threading automatically when COOP/COEP headers are present
if (typeof self !== 'undefined' && self.crossOriginIsolated) {
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);
} else {
  ort.env.wasm.numThreads = 1;
}

export type ModelArch = 'yolov10' | 'rfdetr';

export interface WorkerDetection {
  label: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

type InboundMsg =
  | {
      type: 'load';
      reqId: number;
      buffer: ArrayBuffer;
      filename: string;
      arch: ModelArch;
      normalize: boolean;
      defaultInputSize: number;
    }
  | {
      type: 'setLabels';
      labels: Record<string, string> | null;
    }
  | {
      type: 'detect';
      reqId: number;
      bitmap: ImageBitmap;
      srcW: number;
      srcH: number;
      confThreshold: number;
      nightBoost: boolean;
    }
  | {
      type: 'dispose';
    };

const COCO_80_TARGETS: Record<number, string> = {
  0: 'person',
  1: 'bicycle',
  2: 'car',
  3: 'motorcycle',
  5: 'bus',
  7: 'truck',
};

const COCO_91_TARGETS: Record<number, string> = {
  1: 'person',
  2: 'bicycle',
  3: 'car',
  4: 'motorcycle',
  6: 'bus',
  8: 'truck',
};

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const NIGHT_LUT = new Uint8Array(256).map((_, i) =>
  Math.min(255, Math.round(Math.pow(i / 255, 0.68) * 255))
);

let session: ort.InferenceSession | null = null;
let inputName = 'images';
let inW = 640;
let inH = 640;
let arch: ModelArch = 'yolov10';
let normalizeInput = false;
let customLabels: Record<number, string> | null = null;
let canvas: OffscreenCanvas | null = null;
let ctx: OffscreenCanvasRenderingContext2D | null = null;
let inputBuffer: Float32Array | null = null;
let bufferPadKey = '';

function fillLetterboxPadding(buf: Float32Array, plane: number, normalized: boolean) {
  const g = 114 / 255;
  if (normalized) {
    buf.fill((g - MEAN[0]) / STD[0], 0, plane);
    buf.fill((g - MEAN[1]) / STD[1], plane, 2 * plane);
    buf.fill((g - MEAN[2]) / STD[2], 2 * plane, 3 * plane);
  } else {
    buf.fill(g);
  }
}

function sigmoid(x: number): number {
  if (x < -40) return 0;
  if (x > 40) return 1;
  return 1 / (1 + Math.exp(-x));
}

function normalizeLabel(raw: string): string | null {
  const s = raw.trim().toLowerCase();
  if (/person|pedestrian|human|walker|people/.test(s)) return 'person';
  if (/motorcycle|motorbike|moped/.test(s)) return 'motorcycle';
  if (/scooter/.test(s)) return 'scooter';
  if (/bicycle|bike|cyclist/.test(s)) return 'bicycle';
  if (/bus/.test(s)) return 'bus';
  if (/truck/.test(s)) return 'truck';
  if (/car|sedan|suv|van|vehicle/.test(s)) return 'car';
  return null;
}

function nms(boxes: WorkerDetection[], iouThreshold: number): WorkerDetection[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: WorkerDetection[] = [];
  for (const box of sorted) {
    const areaA = Math.max(1e-6, (box.x2 - box.x1) * (box.y2 - box.y1));
    let drop = false;
    for (const k of kept) {
      if (k.label !== box.label) continue;
      const ix1 = Math.max(box.x1, k.x1);
      const iy1 = Math.max(box.y1, k.y1);
      const ix2 = Math.min(box.x2, k.x2);
      const iy2 = Math.min(box.y2, k.y2);
      const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
      if (inter > 0) {
        const areaB = Math.max(1e-6, (k.x2 - k.x1) * (k.y2 - k.y1));
        if (inter / (areaA + areaB - inter) > iouThreshold) {
          drop = true;
          break;
        }
      }
    }
    if (!drop) kept.push(box);
  }
  return kept;
}

function ensureCanvas(w: number, h: number): OffscreenCanvasRenderingContext2D {
  if (!canvas || canvas.width !== w || canvas.height !== h) {
    canvas = new OffscreenCanvas(w, h);
    ctx = canvas.getContext('2d', { willReadFrequently: true });
  }
  if (!ctx) {
    throw new Error('OffscreenCanvas 2D context unavailable');
  }
  return ctx;
}

function resolveRfDetrClass(classId: number, numClasses: number): string | null {
  if (customLabels && classId in customLabels) {
    return normalizeLabel(customLabels[classId]);
  }
  if (numClasses === 2) {
    return classId === 1 ? 'person' : null;
  }
  if (numClasses >= 80 && classId in COCO_91_TARGETS) {
    return COCO_91_TARGETS[classId];
  }
  return null;
}

function pickRfDetrOutputs(outputs: Record<string, ort.Tensor>): {
  dets: ort.Tensor;
  logits: ort.Tensor;
} | null {
  const entries = Object.entries(outputs);
  if (entries.length < 2) return null;

  const detByName = entries.find(([k]) => /^(dets|pred_boxes|boxes)$/i.test(k));
  const logitByName = entries.find(([k]) => /^(labels|pred_logits|logits)$/i.test(k));
  if (detByName && logitByName) {
    return { dets: detByName[1], logits: logitByName[1] };
  }

  let dets = entries[0][1];
  let logits = entries[1][1];
  if (dets.dims[dets.dims.length - 1] !== 4) {
    dets = entries[1][1];
    logits = entries[0][1];
  }
  return { dets, logits };
}

async function handleLoad(msg: Extract<InboundMsg, { type: 'load' }>) {
  if (session) {
    try {
      await session.release();
    } catch {
      // ignore release failure
    }
    session = null;
  }

  const created = await ort.InferenceSession.create(msg.buffer, {
    executionProviders: ['wasm'],
    logSeverityLevel: 3,
    graphOptimizationLevel: 'all',
  });

  session = created;
  arch = msg.arch;
  normalizeInput = msg.normalize;
  inputName = created.inputNames[0] ?? (arch === 'yolov10' ? 'images' : 'input');

  const meta =
    created.inputMetadata?.find((m) => m.name === inputName) ?? created.inputMetadata?.[0];
  const dims = meta && meta.isTensor ? meta.shape : undefined;
  if (dims && dims.length === 4 && typeof dims[2] === 'number' && typeof dims[3] === 'number') {
    inH = dims[2];
    inW = dims[3];
  } else {
    inH = msg.defaultInputSize;
    inW = msg.defaultInputSize;
  }

  ensureCanvas(inW, inH);
  inputBuffer = new Float32Array(3 * inW * inH);
  bufferPadKey = '';

  self.postMessage({
    type: 'loaded',
    reqId: msg.reqId,
    provider: 'wasm',
    inputSize: inW,
    threads: ort.env.wasm.numThreads ?? 1,
  });
}

async function handleDetect(msg: Extract<InboundMsg, { type: 'detect' }>) {
  const { bitmap, srcW, srcH, confThreshold, nightBoost, reqId } = msg;
  const t0 = performance.now();
  let inputTensor: ort.Tensor | null = null;
  let outputs: Record<string, ort.Tensor> | null = null;

  try {
    if (!session || srcW <= 0 || srcH <= 0) {
      self.postMessage({ type: 'result', reqId, boxes: [], latencyMs: 0 });
      return;
    }

    const drawCtx = ensureCanvas(inW, inH);
    const plane = inW * inH;
    const requiredLen = 3 * plane;
    if (!inputBuffer || inputBuffer.length !== requiredLen) {
      inputBuffer = new Float32Array(requiredLen);
      bufferPadKey = '';
    }
    const floatData = inputBuffer;

    let drawW = inW;
    let drawH = inH;

    if (arch === 'yolov10') {
      // Letterbox top-left preserving aspect ratio (exact match for Ultralytics / Transformers.js YOLOv10)
      const scale = Math.min(inW / srcW, inH / srcH);
      drawW = Math.max(1, Math.round(srcW * scale));
      drawH = Math.max(1, Math.round(srcH * scale));
      const padKey = `${drawW}x${drawH}:${normalizeInput ? 1 : 0}`;
      if (padKey !== bufferPadKey) {
        fillLetterboxPadding(floatData, plane, normalizeInput);
        bufferPadKey = padKey;
      }
      drawCtx.drawImage(bitmap, 0, 0, drawW, drawH);
    } else {
      drawCtx.drawImage(bitmap, 0, 0, inW, inH);
    }

    const { data } = drawCtx.getImageData(0, 0, drawW, drawH);
    const inv255 = 1 / 255;

    if (drawW === inW && drawH === inH) {
      if (normalizeInput) {
        for (let i = 0; i < plane; i++) {
          const p = i * 4;
          const r = nightBoost ? NIGHT_LUT[data[p]] : data[p];
          const g = nightBoost ? NIGHT_LUT[data[p + 1]] : data[p + 1];
          const b = nightBoost ? NIGHT_LUT[data[p + 2]] : data[p + 2];
          floatData[i] = (r * inv255 - MEAN[0]) / STD[0];
          floatData[plane + i] = (g * inv255 - MEAN[1]) / STD[1];
          floatData[2 * plane + i] = (b * inv255 - MEAN[2]) / STD[2];
        }
      } else {
        for (let i = 0; i < plane; i++) {
          const p = i * 4;
          const r = nightBoost ? NIGHT_LUT[data[p]] : data[p];
          const g = nightBoost ? NIGHT_LUT[data[p + 1]] : data[p + 1];
          const b = nightBoost ? NIGHT_LUT[data[p + 2]] : data[p + 2];
          floatData[i] = r * inv255;
          floatData[plane + i] = g * inv255;
          floatData[2 * plane + i] = b * inv255;
        }
      }
    } else if (normalizeInput) {
      for (let y = 0; y < drawH; y++) {
        const srcRow = y * drawW;
        const dstRow = y * inW;
        for (let x = 0; x < drawW; x++) {
          const p = (srcRow + x) * 4;
          const idx = dstRow + x;
          const r = nightBoost ? NIGHT_LUT[data[p]] : data[p];
          const g = nightBoost ? NIGHT_LUT[data[p + 1]] : data[p + 1];
          const b = nightBoost ? NIGHT_LUT[data[p + 2]] : data[p + 2];
          floatData[idx] = (r * inv255 - MEAN[0]) / STD[0];
          floatData[plane + idx] = (g * inv255 - MEAN[1]) / STD[1];
          floatData[2 * plane + idx] = (b * inv255 - MEAN[2]) / STD[2];
        }
      }
    } else {
      for (let y = 0; y < drawH; y++) {
        const srcRow = y * drawW;
        const dstRow = y * inW;
        for (let x = 0; x < drawW; x++) {
          const p = (srcRow + x) * 4;
          const idx = dstRow + x;
          const r = nightBoost ? NIGHT_LUT[data[p]] : data[p];
          const g = nightBoost ? NIGHT_LUT[data[p + 1]] : data[p + 1];
          const b = nightBoost ? NIGHT_LUT[data[p + 2]] : data[p + 2];
          floatData[idx] = r * inv255;
          floatData[plane + idx] = g * inv255;
          floatData[2 * plane + idx] = b * inv255;
        }
      }
    }

    inputTensor = new ort.Tensor('float32', floatData, [1, 3, inH, inW]);
    outputs = await session.run({ [inputName]: inputTensor });

    const rawBoxes: WorkerDetection[] = [];

    if (arch === 'yolov10') {
      const outTensor = outputs[session.outputNames[0]] ?? Object.values(outputs)[0];
      if (outTensor) {
        const preds = (await outTensor.getData()) as Float32Array;
        const count = outTensor.dims[1] ?? Math.floor(preds.length / 6);
        const stride = outTensor.dims[2] ?? 6;
        for (let i = 0; i < count; i++) {
          const off = i * stride;
          const score = preds[off + 4];
          if (score < 0.22) continue;

          const classId = Math.round(preds[off + 5]);
          const label =
            (customLabels && classId in customLabels ? normalizeLabel(customLabels[classId]) : null) ??
            COCO_80_TARGETS[classId] ??
            null;
          if (!label) continue;

          const classThreshold =
            label === 'person' ? Math.max(0.26, confThreshold - 0.14) : confThreshold;
          if (score < classThreshold) continue;

          const x1 = Math.max(0, Math.min(1, preds[off] / drawW));
          const y1 = Math.max(0, Math.min(1, preds[off + 1] / drawH));
          const x2 = Math.max(0, Math.min(1, preds[off + 2] / drawW));
          const y2 = Math.max(0, Math.min(1, preds[off + 3] / drawH));
          const w = x2 - x1;
          const h = y2 - y1;
          if (w < 0.018 || h < 0.024) continue;

          const pixelAspect = (w * srcW) / Math.max(1e-4, h * srcH);
          if (pixelAspect > 4.5 || pixelAspect < 0.16 || w * h > 0.78) continue;

          rawBoxes.push({ label, confidence: score, x1, y1, x2, y2 });
        }
      }
      self.postMessage({
        type: 'result',
        reqId,
        boxes: nms(rawBoxes, 0.65),
        latencyMs: performance.now() - t0,
      });
    } else {
      const picked = pickRfDetrOutputs(outputs);
      if (!picked) {
        self.postMessage({ type: 'result', reqId, boxes: [], latencyMs: performance.now() - t0 });
        return;
      }

      const dets = (await picked.dets.getData()) as Float32Array;
      const logits = (await picked.logits.getData()) as Float32Array;
      const numQueries = picked.dets.dims[1] ?? 300;
      const numClasses = picked.logits.dims[2] ?? 91;

      let maxCoord = 0;
      for (let i = 0; i < Math.min(dets.length, 200); i++) {
        const v = Math.abs(dets[i]);
        if (v > maxCoord) maxCoord = v;
      }
      const normalized = maxCoord <= 1.5;

      for (let q = 0; q < numQueries; q++) {
        const lOff = q * numClasses;
        let bestLabel: string | null = null;
        let bestProb = -1;
        for (let c = 0; c < numClasses; c++) {
          const mapped = resolveRfDetrClass(c, numClasses);
          if (!mapped) continue;
          const prob = sigmoid(logits[lOff + c]);
          if (prob > bestProb) {
            bestProb = prob;
            bestLabel = mapped;
          }
        }
        if (!bestLabel) continue;

        const classThreshold =
          bestLabel === 'person' ? Math.max(0.28, confThreshold - 0.15) : confThreshold;
        if (bestProb < classThreshold) continue;

        const dOff = q * 4;
        let cx = dets[dOff];
        let cy = dets[dOff + 1];
        let bw = dets[dOff + 2];
        let bh = dets[dOff + 3];
        if (!normalized) {
          cx /= inW;
          cy /= inH;
          bw /= inW;
          bh /= inH;
        }

        const x1 = Math.max(0, cx - bw * 0.5);
        const y1 = Math.max(0, cy - bh * 0.5);
        const x2 = Math.min(1, cx + bw * 0.5);
        const y2 = Math.min(1, cy + bh * 0.5);
        const w = x2 - x1;
        const h = y2 - y1;
        if (w < 0.018 || h < 0.024) continue;

        const pixelAspect = (w * srcW) / Math.max(1e-4, h * srcH);
        if (pixelAspect > 4.5 || pixelAspect < 0.16 || w * h > 0.78) continue;

        rawBoxes.push({ label: bestLabel, confidence: bestProb, x1, y1, x2, y2 });
      }

      self.postMessage({
        type: 'result',
        reqId,
        boxes: nms(rawBoxes, 0.52),
        latencyMs: performance.now() - t0,
      });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      reqId,
      message: err instanceof Error ? err.message : 'Detection failed',
    });
  } finally {
    try {
      bitmap.close();
    } catch {
      // ignore close error
    }
    if (inputTensor) {
      try {
        inputTensor.dispose();
      } catch {
        // ignore dispose error
      }
    }
    if (outputs) {
      for (const tensor of Object.values(outputs)) {
        try {
          tensor.dispose();
        } catch {
          // ignore dispose error
        }
      }
    }
  }
}

self.onmessage = async (event: MessageEvent<InboundMsg>) => {
  const msg = event.data;
  if (msg.type === 'setLabels') {
    if (!msg.labels) {
      customLabels = null;
      return;
    }
    const parsed: Record<number, string> = {};
    for (const [k, v] of Object.entries(msg.labels)) {
      const idx = Number(k);
      if (!Number.isNaN(idx)) parsed[idx] = String(v);
    }
    customLabels = parsed;
    return;
  }

  if (msg.type === 'dispose') {
    const sess = session;
    session = null;
    inputBuffer = null;
    if (sess) {
      await sess.release().catch(() => {});
    }
    return;
  }

  if (msg.type === 'load') {
    try {
      await handleLoad(msg);
    } catch (err) {
      self.postMessage({
        type: 'error',
        reqId: msg.reqId,
        message: err instanceof Error ? err.message : 'Could not load model in worker.',
      });
    }
    return;
  }

  if (msg.type === 'detect') {
    await handleDetect(msg);
  }
};
