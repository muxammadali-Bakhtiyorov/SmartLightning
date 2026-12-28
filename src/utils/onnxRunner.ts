import * as ort from 'onnxruntime-web';

ort.env.logLevel = 'error';
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
ort.env.wasm.numThreads = 1;

export interface BrowserDetection {
  label: string;
  confidence: number;
  x1: number; // normalized 0..1
  y1: number;
  x2: number;
  y2: number;
}

export interface BuiltinModelSpec {
  id: string;
  label: string;
  shortLabel: string;
  filename: string;
  url: string;
  approxMb: number;
  inputSize: number;
  normalize: boolean;
  preferWasm: boolean;
  note: string;
}

export const BUILTIN_MODELS: BuiltinModelSpec[] = [
  {
    id: 'rfdetr-nano-q8',
    label: 'RF-DETR Nano (Built-in · 29 MB)',
    shortLabel: 'Built-in Nano · 29 MB',
    filename: 'rfdetr-nano-quantized.onnx',
    url: 'https://huggingface.co/onnx-community/rfdetr_nano-ONNX/resolve/main/onnx/model_quantized.onnx',
    approxMb: 28.8,
    inputSize: 384,
    normalize: false, // Hugging Face RTDetrImageProcessor preprocessor_config: do_normalize=false, do_rescale=true
    preferWasm: true, // int8/uint8 QLinear/DynamicQuantize ops are fastest & most reliable on WASM
    note: 'Fastest for laptops & demos',
  },
  {
    id: 'rfdetr-medium-q8',
    label: 'RF-DETR Medium (Built-in · 33 MB)',
    shortLabel: 'Built-in Medium · 33 MB',
    filename: 'rfdetr-medium-quantized.onnx',
    url: 'https://huggingface.co/onnx-community/rfdetr_medium-ONNX/resolve/main/onnx/model_quantized.onnx',
    approxMb: 33.0,
    inputSize: 576,
    normalize: false,
    preferWasm: true,
    note: 'Higher accuracy on night CCTV',
  },
];

export interface LoadModelOptions {
  normalize?: boolean;
  defaultInputSize?: number;
  preferWasm?: boolean;
}

const DEFAULT_COCO_91: Record<number, string> = {
  1: 'person',
  2: 'bicycle',
  3: 'car',
  4: 'motorcycle',
  6: 'bus',
  8: 'truck',
};

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
// Low-light gamma lift (gamma 0.68) with gentle highlight compression for dark CCTV frames
const NIGHT_LUT = new Uint8Array(256).map((_, i) =>
  Math.min(255, Math.round(Math.pow(i / 255, 0.68) * 255))
);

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

function nms(boxes: BrowserDetection[], iouThreshold = 0.52): BrowserDetection[] {
  if (boxes.length <= 1) return boxes;
  const sorted = [...boxes].sort((a, b) => b.confidence - a.confidence);
  const kept: BrowserDetection[] = [];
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

export async function downloadModelWithProgress(
  url: string,
  approxBytes: number,
  onProgress?: (loadedBytes: number, totalBytes: number) => void
): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Model download failed (HTTP ${res.status}).`);
  }
  const headerLen = Number(res.headers.get('content-length') || 0);
  const totalBytes = headerLen > 0 ? headerLen : approxBytes;

  if (!res.body) {
    const buf = await res.arrayBuffer();
    onProgress?.(buf.byteLength, buf.byteLength);
    return buf;
  }

  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, Math.max(totalBytes, loaded));
    }
  }

  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    combined.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return combined.buffer;
}

export class BrowserRfDetrRunner {
  private session: ort.InferenceSession | null = null;
  private inputName = 'input';
  private inW = 384;
  private inH = 384;
  private normalizeInput = true;
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private customLabels: Record<number, string> | null = null;
  private inputBuffer: Float32Array | null = null;
  private disposed = false;
  public provider = 'wasm';
  public modelName = '';

  constructor() {
    this.canvas = document.createElement('canvas');
    this.canvas.width = 384;
    this.canvas.height = 384;
    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not initialize 2D canvas context');
    this.ctx = ctx;
  }

  public setLabels(map: Record<string, string> | null): void {
    if (!map) {
      this.customLabels = null;
      return;
    }
    const parsed: Record<number, string> = {};
    for (const [k, v] of Object.entries(map)) {
      const idx = Number(k);
      if (!Number.isNaN(idx)) parsed[idx] = String(v);
    }
    this.customLabels = parsed;
  }

  public setNormalize(enabled: boolean): void {
    this.normalizeInput = enabled;
  }

  public async load(
    buffer: ArrayBuffer,
    filename: string,
    options: LoadModelOptions = {}
  ): Promise<{ provider: string; inputSize: number }> {
    const hasWebGpu = typeof navigator !== 'undefined' && 'gpu' in navigator;
    const providers: ('webgpu' | 'wasm')[] = options.preferWasm
      ? ['wasm']
      : hasWebGpu
        ? ['webgpu', 'wasm']
        : ['wasm'];

    let loaded: ort.InferenceSession | null = null;
    let activeProvider = 'wasm';

    for (const ep of providers) {
      try {
        // Clone view so a failed attempt never detaches the caller's ArrayBuffer
        loaded = await ort.InferenceSession.create(buffer.slice(0), {
          executionProviders: [ep],
          logSeverityLevel: 3,
          graphOptimizationLevel: 'all',
        });
        activeProvider = ep;
        break;
      } catch {
        // Fall through to next provider
      }
    }

    if (!loaded) {
      throw new Error('Could not load this ONNX model in the browser.');
    }

    if (this.session) {
      try {
        await this.session.release();
      } catch {
        // ignore release error
      }
      this.session = null;
    }
    this.session = loaded;
    this.provider = activeProvider;
    this.modelName = filename;
    this.inputName = loaded.inputNames[0] ?? 'input';
    this.normalizeInput = options.normalize ?? true;

    const fallbackSize = options.defaultInputSize ?? 384;
    const metaEntry = loaded.inputMetadata?.find((m) => m.name === this.inputName) ?? loaded.inputMetadata?.[0];
    const dims = metaEntry && metaEntry.isTensor ? metaEntry.shape : undefined;
    if (dims && dims.length === 4 && typeof dims[2] === 'number' && typeof dims[3] === 'number') {
      this.inH = dims[2];
      this.inW = dims[3];
    } else {
      this.inH = fallbackSize;
      this.inW = fallbackSize;
    }
    this.canvas.width = this.inW;
    this.canvas.height = this.inH;
    this.inputBuffer = new Float32Array(3 * this.inW * this.inH);

    return { provider: activeProvider, inputSize: this.inW };
  }

  private resolveClassName(classId: number, numClasses: number): string | null {
    if (this.customLabels && classId in this.customLabels) {
      return normalizeLabel(this.customLabels[classId]);
    }
    if (numClasses === 2) {
      return classId === 1 ? 'person' : null;
    }
    if (numClasses >= 80 && classId in DEFAULT_COCO_91) {
      return DEFAULT_COCO_91[classId];
    }
    return null;
  }

  private pickOutputTensors(outputs: Record<string, ort.Tensor>): {
    dets: ort.Tensor;
    logits: ort.Tensor;
  } | null {
    const entries = Object.entries(outputs);
    if (entries.length < 2) return null;

    // Prefer exact tensor names (prevents silent swaps when num_classes === 3)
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

  public async detect(
    source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
    confThreshold = 0.6,
    nightBoost = false
  ): Promise<{ boxes: BrowserDetection[]; latencyMs: number }> {
    if (!this.session || this.disposed) return { boxes: [], latencyMs: 0 };

    const t0 = performance.now();
    const srcW =
      source instanceof HTMLVideoElement
        ? source.videoWidth
        : source instanceof HTMLImageElement
          ? source.naturalWidth || source.width
          : source.width;
    const srcH =
      source instanceof HTMLVideoElement
        ? source.videoHeight
        : source instanceof HTMLImageElement
          ? source.naturalHeight || source.height
          : source.height;
    if (srcW <= 0 || srcH <= 0) {
      return { boxes: [], latencyMs: 0 };
    }

    this.ctx.drawImage(source, 0, 0, this.inW, this.inH);
    const { data } = this.ctx.getImageData(0, 0, this.inW, this.inH);

    const plane = this.inW * this.inH;
    const requiredLen = 3 * plane;
    if (!this.inputBuffer || this.inputBuffer.length !== requiredLen) {
      this.inputBuffer = new Float32Array(requiredLen);
    }
    const floatData = this.inputBuffer;

    if (this.normalizeInput) {
      for (let i = 0; i < plane; i++) {
        const p = i * 4;
        const r = nightBoost ? NIGHT_LUT[data[p]] : data[p];
        const g = nightBoost ? NIGHT_LUT[data[p + 1]] : data[p + 1];
        const b = nightBoost ? NIGHT_LUT[data[p + 2]] : data[p + 2];
        floatData[i] = (r / 255 - MEAN[0]) / STD[0];
        floatData[plane + i] = (g / 255 - MEAN[1]) / STD[1];
        floatData[2 * plane + i] = (b / 255 - MEAN[2]) / STD[2];
      }
    } else {
      const inv255 = 1 / 255;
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

    const inputTensor = new ort.Tensor('float32', floatData, [1, 3, this.inH, this.inW]);
    let outputs: Record<string, ort.Tensor> | null = null;
    try {
      outputs = await this.session.run({ [this.inputName]: inputTensor });
      const picked = this.pickOutputTensors(outputs);
      if (!picked) {
        return { boxes: [], latencyMs: performance.now() - t0 };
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

      const rawBoxes: BrowserDetection[] = [];
      for (let q = 0; q < numQueries; q++) {
        const lOff = q * numClasses;
        // Score target road-user classes directly so multi-label accessories
        // (umbrella, backpack, handbag) never overwrite a pedestrian on the same query.
        let bestLabel: string | null = null;
        let bestProb = -1;
        for (let c = 0; c < numClasses; c++) {
          const mapped = this.resolveClassName(c, numClasses);
          if (!mapped) continue;
          const prob = sigmoid(logits[lOff + c]);
          if (prob > bestProb) {
            bestProb = prob;
            bestLabel = mapped;
          }
        }

        if (!bestLabel) continue;

        // Safety bias: give pedestrians extra sensitivity so dark clothing or umbrellas aren't missed
        const classThreshold =
          bestLabel === 'person' ? Math.max(0.28, confThreshold - 0.15) : confThreshold;
        if (bestProb < classThreshold) continue;

        const dOff = q * 4;
        let cx = dets[dOff];
        let cy = dets[dOff + 1];
        let bw = dets[dOff + 2];
        let bh = dets[dOff + 3];
        if (!normalized) {
          cx /= this.inW;
          cy /= this.inH;
          bw /= this.inW;
          bh /= this.inH;
        }

        const x1 = Math.max(0, cx - bw * 0.5);
        const y1 = Math.max(0, cy - bh * 0.5);
        const x2 = Math.min(1, cx + bw * 0.5);
        const y2 = Math.min(1, cy + bh * 0.5);
        const w = x2 - x1;
        const h = y2 - y1;
        // Reject tiny noise specks (plates, leaves, reflections, curb highlights)
        if (w < 0.018 || h < 0.024) continue;

        // Compute aspect ratio in true source pixels so wide 16:9 frames never drop standing pedestrians
        const pixelAspect = (w * srcW) / Math.max(1e-4, h * srcH);
        if (pixelAspect > 4.5 || pixelAspect < 0.16 || w * h > 0.78) continue;

        rawBoxes.push({ label: bestLabel, confidence: bestProb, x1, y1, x2, y2 });
      }

      return {
        boxes: nms(rawBoxes, 0.52),
        latencyMs: performance.now() - t0,
      };
    } finally {
      try {
        inputTensor.dispose();
      } catch {
        // ignore dispose error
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

  public dispose(): void {
    this.disposed = true;
    const sess = this.session;
    this.session = null;
    this.inputBuffer = null;
    if (sess) {
      void sess.release().catch(() => {});
    }
  }
}
