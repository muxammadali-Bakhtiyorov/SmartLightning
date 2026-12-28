export type ModelArch = 'yolov10' | 'rfdetr';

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
  arch: ModelArch;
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
    id: 'yolov10n-q8',
    arch: 'yolov10',
    label: 'YOLOv10 Nano Fast (2.7 MB)',
    shortLabel: 'Fast · 3 MB',
    filename: 'yolov10n-quantized.onnx',
    url: 'https://huggingface.co/onnx-community/yolov10n/resolve/main/onnx/model_quantized.onnx',
    approxMb: 2.65,
    inputSize: 640,
    normalize: false,
    preferWasm: true,
    note: 'Fastest real-time NMS-free detector',
  },
  {
    id: 'rfdetr-nano-q8',
    arch: 'rfdetr',
    label: 'RF-DETR Nano (29 MB)',
    shortLabel: 'RF-DETR · 29 MB',
    filename: 'rfdetr-nano-quantized.onnx',
    url: 'https://huggingface.co/onnx-community/rfdetr_nano-ONNX/resolve/main/onnx/model_quantized.onnx',
    approxMb: 28.8,
    inputSize: 384,
    normalize: false,
    preferWasm: true,
    note: 'Transformer detector for night CCTV',
  },
];

export interface LoadModelOptions {
  arch?: ModelArch;
  normalize?: boolean;
  defaultInputSize?: number;
  preferWasm?: boolean;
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

interface PendingRequest {
  resolve: (val: unknown) => void;
  reject: (err: Error) => void;
}

/**
 * Lightweight main-thread client that keeps ALL ONNX Runtime WASM execution
 * inside a dedicated Web Worker so video playback and UI stay at 60 FPS.
 */
export class BrowserRfDetrRunner {
  private worker: Worker | null = null;
  private reqSeq = 1;
  private pending = new Map<number, PendingRequest>();
  private inputSize = 640;
  private arch: ModelArch = 'yolov10';
  private disposed = false;
  public provider = 'wasm';
  public threads = 1;
  public modelName = '';

  constructor() {
    this.worker = new Worker(new URL('../workers/detector.worker.ts', import.meta.url), {
      type: 'module',
    });

    this.worker.onmessage = (event: MessageEvent) => {
      const msg = event.data as
        | { type: 'loaded'; reqId: number; provider: string; inputSize: number; threads?: number }
        | { type: 'result'; reqId: number; boxes: BrowserDetection[]; latencyMs: number }
        | { type: 'error'; reqId: number; message: string };

      const entry = this.pending.get(msg.reqId);
      if (!entry) return;
      this.pending.delete(msg.reqId);

      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else {
        entry.resolve(msg);
      }
    };

    this.worker.onerror = (err) => {
      const msg = err.message || 'Detector worker crashed';
      for (const [, entry] of this.pending) {
        entry.reject(new Error(msg));
      }
      this.pending.clear();
    };
  }

  public setLabels(map: Record<string, string> | null): void {
    this.worker?.postMessage({ type: 'setLabels', labels: map });
  }

  public async load(
    buffer: ArrayBuffer,
    filename: string,
    options: LoadModelOptions = {}
  ): Promise<{ provider: string; inputSize: number; threads: number }> {
    if (!this.worker || this.disposed) {
      throw new Error('Detector worker is unavailable.');
    }

    const reqId = this.reqSeq++;
    const modelArch = options.arch ?? 'yolov10';
    const defaultInputSize = options.defaultInputSize ?? (modelArch === 'yolov10' ? 640 : 384);
    const normalize = options.normalize ?? false;
    // Clone so transferring to the worker never detaches the caller's cached ArrayBuffer
    const transferable = buffer.slice(0);

    const res = await new Promise<{ provider: string; inputSize: number; threads?: number }>(
      (resolve, reject) => {
        this.pending.set(reqId, {
          resolve: resolve as (val: unknown) => void,
          reject,
        });
      this.worker!.postMessage(
        {
          type: 'load',
          reqId,
          buffer: transferable,
          filename,
          arch: modelArch,
          normalize,
          defaultInputSize,
        },
        [transferable]
      );
    });

    this.provider = res.provider;
    this.inputSize = res.inputSize;
    this.threads = res.threads ?? 1;
    this.arch = modelArch;
    this.modelName = filename;

    return { provider: this.provider, inputSize: this.inputSize, threads: this.threads };
  }

  public async detect(
    source: HTMLImageElement | HTMLVideoElement | HTMLCanvasElement,
    confThreshold = 0.55,
    nightBoost = false
  ): Promise<{ boxes: BrowserDetection[]; latencyMs: number }> {
    if (!this.worker || this.disposed || !this.modelName) {
      return { boxes: [], latencyMs: 0 };
    }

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

    // Resize on the GPU before crossing the worker boundary to minimize memory transfer
    const maxEdge = Math.max(srcW, srcH);
    let bitmap: ImageBitmap;
    if (this.arch === 'yolov10' && maxEdge > this.inputSize) {
      const scale = this.inputSize / maxEdge;
      const resizeWidth = Math.max(1, Math.round(srcW * scale));
      const resizeHeight = Math.max(1, Math.round(srcH * scale));
      try {
        bitmap = await createImageBitmap(source, {
          resizeWidth,
          resizeHeight,
          resizeQuality: 'low',
        });
      } catch {
        bitmap = await createImageBitmap(source);
      }
    } else if (this.arch === 'rfdetr' && maxEdge > this.inputSize) {
      try {
        bitmap = await createImageBitmap(source, {
          resizeWidth: this.inputSize,
          resizeHeight: this.inputSize,
          resizeQuality: 'low',
        });
      } catch {
        bitmap = await createImageBitmap(source);
      }
    } else {
      bitmap = await createImageBitmap(source);
    }

    if (!this.worker || this.disposed) {
      bitmap.close();
      return { boxes: [], latencyMs: 0 };
    }

    const reqId = this.reqSeq++;
    const res = await new Promise<{ boxes: BrowserDetection[]; latencyMs: number }>(
      (resolve, reject) => {
        this.pending.set(reqId, {
          resolve: resolve as (val: unknown) => void,
          reject,
        });
      try {
        this.worker!.postMessage(
          {
            type: 'detect',
            reqId,
            bitmap,
            srcW,
            srcH,
            confThreshold,
            nightBoost,
          },
          [bitmap]
        );
      } catch (err) {
        this.pending.delete(reqId);
        bitmap.close();
        reject(err instanceof Error ? err : new Error('Failed to send frame to worker'));
      }
    });

    return { boxes: res.boxes, latencyMs: res.latencyMs };
  }

  public dispose(): void {
    this.disposed = true;
    for (const [, entry] of this.pending) {
      entry.reject(new Error('Detector disposed'));
    }
    this.pending.clear();
    if (this.worker) {
      try {
        this.worker.postMessage({ type: 'dispose' });
      } catch {
        // ignore
      }
      this.worker.terminate();
      this.worker = null;
    }
  }
}
