import React, { useEffect, useRef, useState } from 'react';
import { Camera, Link2, MapPin, Pause, Play, RotateCcw, SunMedium, Trash2, Upload } from 'lucide-react';
import { CLASS_DISPLAY } from '../data/lighting';
import { clearCachedModel, loadCachedModel, saveCachedModel } from '../utils/modelCache';
import {
  BUILTIN_MODELS,
  BrowserDetection,
  BrowserRfDetrRunner,
  BuiltinModelSpec,
  downloadModelWithProgress,
} from '../utils/onnxRunner';

interface PlacedPole {
  id: string;
  x: number; // normalized 0..1 matching exact camera frame coords
  y: number;
  radius: number; // normalized radius
  dim: number; // 0..1 current smooth brightness
  targetDim: number;
  reason: string;
  lastActiveSec: number;
}

interface TrackedObj {
  id: number;
  label: string;
  x: number; // foot-point normalized 0..1
  y: number;
  vx: number;
  vy: number;
  speed: number;
  confidence: number;
  hits: number;
  lastSeenSec: number;
  lastMovedSec: number;
  stationarySec: number;
  isParked: boolean;
  box: BrowserDetection;
}

const DEFAULT_POLES: Omit<PlacedPole, 'dim' | 'targetDim' | 'reason' | 'lastActiveSec'>[] = [
  { id: 'P1', x: 0.22, y: 0.72, radius: 0.2 },
  { id: 'P2', x: 0.5, y: 0.66, radius: 0.2 },
  { id: 'P3', x: 0.78, y: 0.72, radius: 0.2 },
];

const SAMPLE_PHOTOS = [
  {
    id: 'crosswalk',
    label: 'Sample: Night Crosswalk',
    url: '/src/assets/images/gallery_crosswalk_night_1798377042395.jpg',
  },
  {
    id: 'avenue',
    label: 'Sample: Night Avenue',
    url: '/src/assets/images/gallery_avenue_traffic_1798377041939.jpg',
  },
];

const DEFAULT_R2_MODEL_URL =
  'https://pub-faa3f6c010734cf69fdf999760c3566f.r2.dev/rfdetr-coco.onnx';
const DEFAULT_R2_LABELS_URL =
  'https://pub-faa3f6c010734cf69fdf999760c3566f.r2.dev/labels_coco.json';
const DEFAULT_R2_SIZE_BYTES = 115506412;

const MOVE_THRESHOLD = 0.012; // normalized screen units / sec
const BASE_FLOOR_DIM = 0.08; // nearly off standby when no active moving target or human
const MIN_VIDEO_HITS = 3; // Require 3 consecutive/matching detections on video/webcam to drop 1-frame ghosts

// Inner SVG padding so edge poles & labels never clip off the Live Lamp Map
const MAP_W = 100;
const MAP_H = 76;
const MAP_PAD_X = 9;
const MAP_PAD_Y = 12;
const mapX = (nx: number) => MAP_PAD_X + nx * (MAP_W - MAP_PAD_X * 2);
const mapY = (ny: number) => MAP_PAD_Y + ny * (MAP_H - MAP_PAD_Y * 2);

function makeDefaultPoles(): PlacedPole[] {
  return DEFAULT_POLES.map((p) => ({
    ...p,
    dim: BASE_FLOOR_DIM,
    targetDim: BASE_FLOOR_DIM,
    reason: 'Standby',
    lastActiveSec: -999,
  }));
}

export const LiveModelTester: React.FC = () => {
  const runnerRef = useRef<BrowserRfDetrRunner | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const rafRef = useRef<number>(0);
  const busyRef = useRef(false);
  const streamRef = useRef<MediaStream | null>(null);
  const mediaUrlRef = useRef<string | null>(null);
  const tracksRef = useRef<TrackedObj[]>([]);
  const nextTrackIdRef = useRef(1);
  const polesRef = useRef<PlacedPole[]>(makeDefaultPoles());
  const clockRef = useRef(0);
  const lastFrameTimeRef = useRef(performance.now());
  const lastBoxesRef = useRef<BrowserDetection[]>([]);

  const [modelStatus, setModelStatus] = useState<'empty' | 'loading' | 'ready' | 'error'>('empty');
  const [modelInfo, setModelInfo] = useState<string>('Upload your trained .onnx or paste a Cloudflare R2 URL.');
  const [modelCached, setModelCached] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState<{ loadedMb: number; totalMb: number } | null>(null);
  const [showUrlBar, setShowUrlBar] = useState(false);
  const [r2ModelUrl, setR2ModelUrl] = useState(
    () => (import.meta.env.VITE_DEFAULT_MODEL_URL as string | undefined) || DEFAULT_R2_MODEL_URL
  );
  const [r2LabelsUrl, setR2LabelsUrl] = useState(
    () => (import.meta.env.VITE_DEFAULT_LABELS_URL as string | undefined) || DEFAULT_R2_LABELS_URL
  );
  const [labelsName, setLabelsName] = useState<string>('Auto (COCO-91 defaults)');
  const [mediaKind, setMediaKind] = useState<'none' | 'image' | 'video' | 'webcam'>('none');
  const [mediaUrl, setMediaUrl] = useState<string>('');
  const [playing, setPlaying] = useState(true);
  const [conf, setConf] = useState(0.6); // Higher default rejects low-light concrete/glare false positives
  const [parkedTimeout, setParkedTimeout] = useState(6);
  const [placePoleMode, setPlacePoleMode] = useState(false);
  const [nightBoost, setNightBoost] = useState(false);
  const [normalizeInput, setNormalizeInput] = useState(true);

  const [uiTracks, setUiTracks] = useState<TrackedObj[]>([]);
  const [uiPoles, setUiPoles] = useState<PlacedPole[]>(() => makeDefaultPoles());
  const [latencyMs, setLatencyMs] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string>('');

  const confRef = useRef(conf);
  confRef.current = conf;
  const nightBoostRef = useRef(nightBoost);
  nightBoostRef.current = nightBoost;
  const parkedTimeoutRef = useRef(parkedTimeout);
  parkedTimeoutRef.current = parkedTimeout;
  const mediaKindRef = useRef(mediaKind);
  mediaKindRef.current = mediaKind;

  // Match detections to existing tracks, compute movement, apply parked rule, update pole dimming
  const stepTrackerAndPoles = (detections: BrowserDetection[], dt: number, isStaticImage = false) => {
    clockRef.current += dt;
    const now = clockRef.current;
    const tracks = tracksRef.current;
    const matched = new Set<number>();

    for (const det of detections) {
      const fx = (det.x1 + det.x2) * 0.5;
      const fy = det.y2;

      let best: TrackedObj | null = null;
      let bestDist = 0.14;
      for (const tr of tracks) {
        if (matched.has(tr.id) || tr.label !== det.label) continue;
        const d = Math.hypot(fx - tr.x, fy - tr.y);
        if (d < bestDist) {
          bestDist = d;
          best = tr;
        }
      }

      if (!best) {
        tracks.push({
          id: nextTrackIdRef.current++,
          label: det.label,
          x: fx,
          y: fy,
          vx: 0,
          vy: 0,
          speed: 0,
          confidence: det.confidence,
          hits: isStaticImage ? MIN_VIDEO_HITS : 1,
          lastSeenSec: now,
          lastMovedSec: now,
          stationarySec: 0,
          isParked: false,
          box: det,
        });
      } else {
        const ageDt = Math.max(0.05, now - best.lastSeenSec);
        const instVx = (fx - best.x) / ageDt;
        const instVy = (fy - best.y) / ageDt;
        best.vx = best.vx * 0.65 + instVx * 0.35;
        best.vy = best.vy * 0.65 + instVy * 0.35;
        best.speed = Math.hypot(best.vx, best.vy);
        best.x = fx;
        best.y = fy;
        best.confidence = det.confidence;
        best.hits = Math.min(999, best.hits + 1);
        best.lastSeenSec = now;
        best.box = det;

        if (!isStaticImage && best.speed >= MOVE_THRESHOLD) {
          best.lastMovedSec = now;
        }
        best.stationarySec = Math.max(0, now - best.lastMovedSec);
        // Core user rule:
        // Humans NEVER turn off; cars/bikes/scooters/motorcycles dim off once parked past timeout.
        best.isParked = best.label !== 'person' && best.stationarySec >= parkedTimeoutRef.current;
        matched.add(best.id);
      }
    }

    // Expire objects unseen for > 1.5s
    tracksRef.current = tracks.filter((t) => now - t.lastSeenSec <= 1.5);
    // Only surface & trigger poles for confirmed tracks (stops 1-frame glare ghosts on video)
    const confirmed = tracksRef.current.filter((t) => isStaticImage || t.hits >= MIN_VIDEO_HITS);

    // Update every pole using the exact real positions aligned with the camera frame
    const nextPoles = polesRef.current.map((pole) => {
      let target = 0; // turn OFF (0%) unless a moving object or human is near
      let reason = 'Off — empty';

      for (const tr of confirmed) {
        const dist = Math.hypot(tr.x - pole.x, tr.y - pole.y);
        if (dist > pole.radius) continue;

        if (tr.label === 'person') {
          if (0.78 >= target) {
            target = 0.78;
            reason = `Human #${tr.id} — stays ON`;
          }
          pole.lastActiveSec = now;
        } else if (tr.isParked) {
          if (reason === 'Off — empty') {
            reason = `Parked ${tr.label} — OFF`;
          }
        } else if (tr.speed >= MOVE_THRESHOLD || tr.stationarySec < 2.2) {
          const dimVal = CLASS_DISPLAY[tr.label] ? CLASS_DISPLAY[tr.label].targetDimPct / 100 : 0.9;
          if (dimVal > target) {
            target = dimVal;
            reason = `Moving ${tr.label} #${tr.id}`;
          }
          pole.lastActiveSec = now;
        } else if (reason === 'Off — empty') {
          const left = Math.max(0, parkedTimeoutRef.current - tr.stationarySec);
          target = BASE_FLOOR_DIM;
          reason = `Stopped ${tr.label} (${left.toFixed(0)}s left)`;
        }
      }

      // Brief 2.0s hold right after a moving object leaves
      if (target === 0 && now - pole.lastActiveSec < 2.0) {
        target = 0.35 * (1 - (now - pole.lastActiveSec) / 2.0);
        reason = 'Fading down';
      }

      // Smooth fade up/down
      const maxUp = 1.6 * dt;
      const maxDown = 0.55 * dt;
      const diff = target - pole.dim;
      const dim = diff > 0 ? pole.dim + Math.min(diff, maxUp) : pole.dim + Math.max(diff, -maxDown);

      return {
        ...pole,
        dim: Math.max(0, Math.min(1, dim)),
        targetDim: target,
        reason,
      };
    });

    polesRef.current = nextPoles;
    setUiTracks(confirmed.map((t) => ({ ...t })));
    setUiPoles(nextPoles);
  };

  // Initialize runner & auto-restore cached model (or hosted /models/rfdetr-coco.onnx if present)
  useEffect(() => {
    const runner = new BrowserRfDetrRunner();
    runnerRef.current = runner;
    let cancelled = false;

    const bootstrapModel = async () => {
      const cached = await loadCachedModel();
      if (cancelled) return;

      if (cached) {
        setModelStatus('loading');
        setModelInfo(`Restoring saved ${cached.name}…`);
        try {
          const info = await runner.load(cached.buffer, cached.name, {
            normalize: cached.normalize,
            defaultInputSize: cached.defaultInputSize,
            preferWasm: cached.preferWasm,
          });
          if (cancelled) return;
          setModelStatus('ready');
          setModelCached(true);
          setNormalizeInput(cached.normalize);
          setModelInfo(`${cached.name} · ${info.provider.toUpperCase()} · ${info.inputSize}×${info.inputSize} (saved in browser)`);
          return;
        } catch {
          await clearCachedModel();
        }
      }

      // Auto-load from Cloudflare R2 (env override or configured default bucket)
      try {
        const envModelUrl = (
          (import.meta.env.VITE_DEFAULT_MODEL_URL as string | undefined) || DEFAULT_R2_MODEL_URL
        ).trim();
        const envLabelsUrl = (
          (import.meta.env.VITE_DEFAULT_LABELS_URL as string | undefined) || DEFAULT_R2_LABELS_URL
        ).trim();
        const customUrl = envModelUrl || '/models/rfdetr-coco.onnx';
        const head = await fetch(customUrl, { method: 'HEAD' });
        const ct = head.headers.get('content-type') || '';
        if (!cancelled && head.ok && !ct.includes('text/html')) {
          const filename = customUrl.split('/').pop()?.split('?')[0] || 'rfdetr-coco.onnx';
          setModelStatus('loading');
          setModelInfo(envModelUrl ? `Fetching ${filename} from Cloudflare R2…` : 'Loading site default model…');
          const buf = await downloadModelWithProgress(customUrl, DEFAULT_R2_SIZE_BYTES, (loaded, total) => {
            if (!cancelled) {
              setDownloadProgress({ loadedMb: loaded / 1048576, totalMb: total / 1048576 });
            }
          });
          // Load explicit labels URL, or sibling labels.json in the same R2 folder
          const guessedLabelsUrl =
            envLabelsUrl || (envModelUrl ? envModelUrl.replace(/[^/?#]+(\?.*)?$/, 'labels.json') : '');
          if (guessedLabelsUrl) {
            try {
              const lRes = await fetch(guessedLabelsUrl);
              if (lRes.ok) {
                const lJson = (await lRes.json()) as Record<string, string>;
                runner.setLabels(lJson);
                const labelFile = guessedLabelsUrl.split('/').pop()?.split('?')[0] || 'labels.json';
                if (!cancelled) setLabelsName(`${labelFile} (R2)`);
              }
            } catch {
              // Optional labels file missing — fall back to COCO defaults
            }
          }
          const info = await runner.load(buf, filename, {
            normalize: true,
            defaultInputSize: 384,
            preferWasm: false,
          });
          if (cancelled) return;
          await saveCachedModel({
            name: filename,
            sizeBytes: buf.byteLength,
            normalize: true,
            defaultInputSize: info.inputSize,
            preferWasm: false,
            source: 'url',
            buffer: buf,
          });
          setDownloadProgress(null);
          setModelStatus('ready');
          setModelCached(true);
          setModelInfo(`${filename} · ${info.provider.toUpperCase()} · ${info.inputSize}×${info.inputSize} (R2 cached)`);
        }
      } catch {
        // No R2 or self-hosted model configured — user can upload .onnx or paste an R2 URL
      }
    };

    void bootstrapModel();

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
      if (mediaUrlRef.current) URL.revokeObjectURL(mediaUrlRef.current);
      runner.dispose();
    };
  }, []);

  // Continuous loop updating video/webcam detection AND parked timer for static photos
  useEffect(() => {
    cancelAnimationFrame(rafRef.current);
    if (mediaKind === 'none') return;

    let active = true;
    lastFrameTimeRef.current = performance.now();

    const tick = async () => {
      if (!active) return;
      const nowMs = performance.now();
      const dt = Math.min(0.25, Math.max(0.016, (nowMs - lastFrameTimeRef.current) / 1000));
      lastFrameTimeRef.current = nowMs;

      if ((mediaKind === 'video' || mediaKind === 'webcam') && modelStatus === 'ready') {
        const vid = videoRef.current;
        if (vid && vid.readyState >= 2 && !vid.paused && !busyRef.current && runnerRef.current) {
          busyRef.current = true;
          try {
            const res = await runnerRef.current.detect(vid, confRef.current, nightBoostRef.current);
            lastBoxesRef.current = res.boxes;
            if (active) setLatencyMs(res.latencyMs);
          } catch {
            // ignore transient frame errors
          } finally {
            busyRef.current = false;
          }
        }
        stepTrackerAndPoles(lastBoxesRef.current, dt, false);
      } else if (mediaKind === 'image' && modelStatus === 'ready') {
        // Keep stationary timer & pole fade running live on static photos too
        stepTrackerAndPoles(lastBoxesRef.current, dt, true);
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      active = false;
      cancelAnimationFrame(rafRef.current);
    };
  }, [mediaKind, modelStatus]);

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  const runOnceOnImage = async () => {
    if (!runnerRef.current || !imgRef.current || !runnerRef.current.modelName) return;
    const res = await runnerRef.current.detect(imgRef.current, confRef.current, nightBoostRef.current);
    lastBoxesRef.current = res.boxes;
    tracksRef.current = [];
    setLatencyMs(res.latencyMs);
    stepTrackerAndPoles(res.boxes, 0.05, true);
  };

  useEffect(() => {
    if (runnerRef.current) {
      runnerRef.current.setNormalize(normalizeInput);
    }
    if (mediaKind === 'image' && modelStatus === 'ready' && imgRef.current?.complete) {
      void runOnceOnImage();
    }
  }, [conf, nightBoost, normalizeInput]);

  const handleLoadBuiltin = async (spec: BuiltinModelSpec) => {
    if (!runnerRef.current) return;
    setModelStatus('loading');
    setErrorMsg('');
    setDownloadProgress({ loadedMb: 0, totalMb: spec.approxMb });
    setModelInfo(`Downloading ${spec.shortLabel}…`);
    try {
      const buf = await downloadModelWithProgress(
        spec.url,
        spec.approxMb * 1048576,
        (loaded, total) => {
          setDownloadProgress({ loadedMb: loaded / 1048576, totalMb: total / 1048576 });
        }
      );
      setModelInfo(`Initializing ${spec.filename} in browser…`);
      const info = await runnerRef.current.load(buf, spec.filename, {
        normalize: spec.normalize,
        defaultInputSize: spec.inputSize,
        preferWasm: spec.preferWasm,
      });
      await saveCachedModel({
        name: spec.filename,
        sizeBytes: buf.byteLength,
        normalize: spec.normalize,
        defaultInputSize: info.inputSize,
        preferWasm: spec.preferWasm,
        source: 'builtin',
        modelId: spec.id,
        buffer: buf,
      });
      setDownloadProgress(null);
      setModelStatus('ready');
      setModelCached(true);
      setNormalizeInput(spec.normalize);
      setLabelsName('Auto (COCO-91 built-in)');
      setModelInfo(`${spec.filename} · ${info.provider.toUpperCase()} · ${info.inputSize}×${info.inputSize} (saved in browser)`);
      if (mediaKindRef.current === 'image' && imgRef.current?.complete) {
        void runOnceOnImage();
      }
    } catch (err) {
      setDownloadProgress(null);
      setModelStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Could not download built-in model.');
    }
  };

  const handleLoadModel = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !runnerRef.current) return;
    setModelStatus('loading');
    setErrorMsg('');
    setDownloadProgress(null);
    try {
      const buf = await file.arrayBuffer();
      const info = await runnerRef.current.load(buf, file.name, {
        normalize: true,
        defaultInputSize: 384,
        preferWasm: false,
      });
      await saveCachedModel({
        name: file.name,
        sizeBytes: buf.byteLength,
        normalize: true,
        defaultInputSize: info.inputSize,
        preferWasm: false,
        source: 'upload',
        buffer: buf,
      });
      setModelStatus('ready');
      setModelCached(true);
      setModelInfo(`${file.name} · ${info.provider.toUpperCase()} · ${info.inputSize}×${info.inputSize} (saved in browser)`);
      if (mediaKind === 'image' && imgRef.current?.complete) {
        void runOnceOnImage();
      }
    } catch (err) {
      setModelStatus('error');
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load model.');
    }
  };

  const handleLoadFromUrl = async () => {
    const modelUrl = r2ModelUrl.trim();
    if (!modelUrl || !runnerRef.current) return;
    if (!/^https?:\/\//i.test(modelUrl) && !modelUrl.startsWith('/')) {
      setErrorMsg('Enter a valid https:// Cloudflare R2 URL (or /models/... path).');
      return;
    }

    const filename = modelUrl.split('/').pop()?.split('?')[0] || 'rfdetr-lumenpath.onnx';
    setModelStatus('loading');
    setErrorMsg('');
    setDownloadProgress({ loadedMb: 0, totalMb: 45 });
    setModelInfo(`Fetching ${filename} from URL…`);

    try {
      const buf = await downloadModelWithProgress(modelUrl, 45 * 1024 * 1024, (loaded, total) => {
        setDownloadProgress({ loadedMb: loaded / 1048576, totalMb: total / 1048576 });
      });

      const explicitLabels = r2LabelsUrl.trim();
      const labelsToTry = explicitLabels || modelUrl.replace(/[^/?#]+(\?.*)?$/, 'labels.json');
      try {
        const lRes = await fetch(labelsToTry);
        if (lRes.ok) {
          const lJson = (await lRes.json()) as Record<string, string>;
          runnerRef.current.setLabels(lJson);
          setLabelsName(explicitLabels ? 'Custom labels URL' : 'labels.json (auto-loaded)');
        }
      } catch {
        // Keep existing or default labels if no sibling labels.json is hosted
      }

      const info = await runnerRef.current.load(buf, filename, {
        normalize: true,
        defaultInputSize: 384,
        preferWasm: false,
      });
      await saveCachedModel({
        name: filename,
        sizeBytes: buf.byteLength,
        normalize: true,
        defaultInputSize: info.inputSize,
        preferWasm: false,
        source: 'url',
        buffer: buf,
      });
      setDownloadProgress(null);
      setModelStatus('ready');
      setModelCached(true);
      setShowUrlBar(false);
      setModelInfo(`${filename} · ${info.provider.toUpperCase()} · ${info.inputSize}×${info.inputSize} (R2 cached)`);
      if (mediaKindRef.current === 'image' && imgRef.current?.complete) {
        void runOnceOnImage();
      }
    } catch (err) {
      setDownloadProgress(null);
      setModelStatus('error');
      setErrorMsg(
        err instanceof Error
          ? `${err.message} Check public access and CORS on the host URL.`
          : 'Could not fetch model from URL.'
      );
    }
  };

  const handleForgetModel = async () => {
    await clearCachedModel();
    setModelCached(false);
    setModelStatus('empty');
    setModelInfo('Saved model cleared. Upload your trained .onnx or paste a Cloudflare R2 URL.');
    lastBoxesRef.current = [];
    tracksRef.current = [];
    setUiTracks([]);
  };

  const handleLoadLabels = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !runnerRef.current) return;
    try {
      const text = await file.text();
      const json = JSON.parse(text) as Record<string, string>;
      runnerRef.current.setLabels(json);
      setLabelsName(file.name);
      if (mediaKind === 'image' && imgRef.current?.complete) {
        void runOnceOnImage();
      }
    } catch {
      setErrorMsg('Could not parse labels JSON file.');
    }
  };

  const handleUploadMedia = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopWebcam();
    setErrorMsg('');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    setUiTracks([]);
    if (mediaUrlRef.current) URL.revokeObjectURL(mediaUrlRef.current);
    const url = URL.createObjectURL(file);
    mediaUrlRef.current = url;
    setMediaUrl(url);
    if (file.type.startsWith('video/')) {
      setMediaKind('video');
      setPlaying(true);
    } else {
      setMediaKind('image');
    }
  };

  const handleLoadSamplePhoto = (url: string) => {
    stopWebcam();
    setErrorMsg('');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    setUiTracks([]);
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }
    setMediaUrl(url);
    setMediaKind('image');
  };

  const handleStartWebcam = async () => {
    setErrorMsg('');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    setUiTracks([]);
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      streamRef.current = stream;
      setMediaKind('webcam');
      setPlaying(true);
      window.setTimeout(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
      }, 40);
    } catch {
      setErrorMsg('Camera permission was blocked or no webcam was found.');
    }
  };

  const handleClearMedia = () => {
    stopWebcam();
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }
    setMediaUrl('');
    setMediaKind('none');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    setUiTracks([]);
    setLatencyMs(0);
  };

  const togglePlay = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      void v.play();
      setPlaying(true);
    } else {
      v.pause();
      setPlaying(false);
    }
  };

  const handleMediaClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!placePoleMode) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = Math.max(0.04, Math.min(0.96, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0.08, Math.min(0.96, (e.clientY - rect.top) / rect.height));
    const nextIdx = polesRef.current.length + 1;
    const newPole: PlacedPole = {
      id: `P${nextIdx}`,
      x,
      y,
      radius: 0.2,
      dim: 0,
      targetDim: 0,
      reason: 'Off — empty',
      lastActiveSec: -999,
    };
    polesRef.current = [...polesRef.current, newPole];
    setUiPoles([...polesRef.current]);
  };

  const handleResetPoles = () => {
    const fresh = makeDefaultPoles();
    polesRef.current = fresh;
    setUiPoles(fresh);
  };

  const handleClearPoles = () => {
    polesRef.current = [];
    setUiPoles([]);
  };

  const handleRemovePole = (id: string) => {
    polesRef.current = polesRef.current.filter((p) => p.id !== id);
    setUiPoles([...polesRef.current]);
  };

  const dlPct =
    downloadProgress && downloadProgress.totalMb > 0
      ? Math.min(100, Math.round((downloadProgress.loadedMb / downloadProgress.totalMb) * 100))
      : 0;

  return (
    <div className="mt-10 overflow-hidden rounded-xl border border-white/10 bg-[#0d121a]">
      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/8 bg-[#111722] px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-3 py-2 text-xs font-semibold text-[#080b10] transition-colors hover:bg-amber-400 cursor-pointer whitespace-nowrap shrink-0">
            <Upload className="h-3.5 w-3.5" />
            <span>{modelStatus === 'ready' ? 'Swap .onnx' : 'Upload .onnx'}</span>
            <input type="file" accept=".onnx" onChange={handleLoadModel} className="hidden" />
          </label>

          <button
            onClick={() => setShowUrlBar((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              showUrlBar
                ? 'bg-sky-500/20 border-sky-400/50 text-sky-200'
                : 'bg-white/5 border-white/12 text-slate-200 hover:bg-white/10'
            }`}
            title="Fetch your trained .onnx and labels.json from a public Cloudflare R2 URL"
          >
            <Link2 className="h-3.5 w-3.5 text-sky-400" />
            <span>R2 URL</span>
          </button>

          <label className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-2.5 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0">
            <span>Labels JSON</span>
            <input type="file" accept=".json" onChange={handleLoadLabels} className="hidden" />
          </label>

          <label className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-2.5 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0">
            <Upload className="h-3.5 w-3.5 text-sky-400" />
            <span>Photo / Video</span>
            <input type="file" accept="image/*,video/*" onChange={handleUploadMedia} className="hidden" />
          </label>

          <button
            onClick={handleStartWebcam}
            className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-2.5 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Camera className="h-3.5 w-3.5 text-emerald-400" />
            <span>Webcam</span>
          </button>

          <button
            onClick={() => setPlacePoleMode((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              placePoleMode
                ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                : 'bg-white/5 border-white/12 text-slate-200 hover:bg-white/10'
            }`}
            title="Click directly on real streetlamp positions in the video to align the map"
          >
            <MapPin className="h-3.5 w-3.5" />
            <span>{placePoleMode ? 'Clicking Poles: ON' : 'Place Poles'}</span>
          </button>

          {mediaKind === 'video' && (
            <button
              onClick={togglePlay}
              className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-2.5 py-2 text-xs font-medium text-slate-200 hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0"
            >
              {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            </button>
          )}

          {mediaKind !== 'none' && (
            <button
              onClick={handleClearMedia}
              className="inline-flex items-center rounded-md border border-white/10 px-2 py-2 text-xs text-slate-400 hover:text-red-300 hover:border-red-400/40 cursor-pointer"
              aria-label="Clear media"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          )}
          <button
            onClick={() => setNightBoost((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              nightBoost
                ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                : 'bg-white/5 border-white/12 text-slate-200 hover:bg-white/10'
            }`}
            title="Lift shadow brightness before running detection on dark footage"
          >
            <SunMedium className="h-3.5 w-3.5" />
            <span>{nightBoost ? 'Night Boost: ON' : 'Night Boost'}</span>
          </button>

          <button
            onClick={() => setNormalizeInput((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-2.5 py-2 text-xs font-mono text-slate-200 transition-colors hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0"
            title="Switch input tensor scaling between ImageNet mean/std and 0-1 range"
          >
            <span>{normalizeInput ? 'Scale: ImageNet' : 'Scale: 0–1'}</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
          <label
            className="flex items-center gap-2 whitespace-nowrap"
            title="Higher confidence cuts false alarms like concrete patches, plates, or bushes"
          >
            <span>Conf</span>
            <input
              type="range"
              min={0.25}
              max={0.9}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(Number(e.target.value))}
              className="w-20 accent-amber-500 cursor-pointer"
            />
            <span className="font-mono tabular-nums text-white w-8 text-right">{Math.round(conf * 100)}%</span>
          </label>
          <label
            className="flex items-center gap-2 whitespace-nowrap"
            title="Seconds before a stopped car, bike, or scooter dims the lamp off (humans NEVER dim off)"
          >
            <span>Park Off</span>
            <input
              type="range"
              min={3}
              max={25}
              step={1}
              value={parkedTimeout}
              onChange={(e) => setParkedTimeout(Number(e.target.value))}
              className="w-20 accent-amber-500 cursor-pointer"
            />
            <span className="font-mono tabular-nums text-amber-300 w-7 text-right">{parkedTimeout}s</span>
          </label>
        </div>
      </div>

      {/* Optional Cloudflare R2 URL bar */}
      {showUrlBar && (
        <div className="flex flex-wrap items-center gap-2 border-b border-white/8 bg-[#0b1017] px-5 py-2.5">
          <input
            type="url"
            value={r2ModelUrl}
            onChange={(e) => setR2ModelUrl(e.target.value)}
            placeholder="https://pub-xxxx.r2.dev/rfdetr-lumenpath.onnx"
            className="min-w-[240px] flex-1 rounded-md border border-white/12 bg-[#070a0f] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-400/60 focus:outline-none"
          />
          <input
            type="url"
            value={r2LabelsUrl}
            onChange={(e) => setR2LabelsUrl(e.target.value)}
            placeholder="Optional labels.json URL (auto-tries sibling)"
            className="min-w-[210px] rounded-md border border-white/12 bg-[#070a0f] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-amber-400/60 focus:outline-none"
          />
          <button
            onClick={() => void handleLoadFromUrl()}
            disabled={modelStatus === 'loading' || !r2ModelUrl.trim()}
            className="rounded-md bg-sky-500 px-3 py-1.5 text-xs font-semibold text-[#080b10] hover:bg-sky-400 disabled:opacity-50 cursor-pointer whitespace-nowrap"
          >
            {modelStatus === 'loading' && downloadProgress ? `${dlPct}%` : 'Fetch & Cache'}
          </button>
        </div>
      )}

      {/* Download progress strip */}
      {downloadProgress && (
        <div className="border-b border-white/8 bg-[#0b1017] px-5 py-2">
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-300 mb-1">
            <span>Downloading model (cached automatically in browser for next visit)…</span>
            <span>
              {downloadProgress.loadedMb.toFixed(1)} / {downloadProgress.totalMb.toFixed(1)} MB ({dlPct}%)
            </span>
          </div>
          <div className="h-1.5 w-full rounded bg-white/10 overflow-hidden">
            <div className="h-full bg-amber-400 transition-all duration-150" style={{ width: `${dlPct}%` }} />
          </div>
        </div>
      )}

      {/* Side-by-Side: Camera Feed (Left) + Live Synchronized Lamp Map (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* Left: Real Camera Feed with Poles & Detection Boxes */}
        <div className="lg:col-span-8 relative bg-[#070a0f] min-h-[420px] flex items-center justify-center border-b lg:border-b-0 lg:border-r border-white/8">
          {mediaKind === 'none' ? (
            <div className="px-6 py-14 text-center max-w-lg">
              <p className="text-base font-medium text-white">
                Load your trained night-CCTV model
              </p>
              <p className="mt-2 text-sm text-slate-400 leading-relaxed">
                Upload your fine-tuned <span className="font-mono text-slate-200">rfdetr-lumenpath.onnx</span> or connect a public <span className="text-sky-300 font-medium">Cloudflare R2 URL</span> so visitors fetch your real model automatically. Cached in the browser after one load.
              </p>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
                <label className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2 text-xs font-semibold text-[#080b10] hover:bg-amber-400 cursor-pointer">
                  <Upload className="h-3.5 w-3.5" />
                  <span>Upload .onnx Model</span>
                  <input type="file" accept=".onnx" onChange={handleLoadModel} className="hidden" />
                </label>
                <button
                  onClick={() => setShowUrlBar(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-sky-400/40 bg-sky-500/10 px-4 py-2 text-xs font-semibold text-sky-200 hover:bg-sky-500/20 cursor-pointer"
                >
                  <Link2 className="h-3.5 w-3.5" />
                  <span>Paste Cloudflare R2 URL</span>
                </button>
              </div>

              <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
                {SAMPLE_PHOTOS.map((s) => (
                  <button
                    key={s.id}
                    onClick={() => handleLoadSamplePhoto(s.url)}
                    className="rounded-md border border-white/12 bg-white/5 px-3 py-1.5 text-xs text-slate-200 hover:bg-white/10 cursor-pointer"
                  >
                    {s.label}
                  </button>
                ))}
              </div>

              <p className="mt-5 text-[11px] text-slate-500">
                Testing without a custom file?{' '}
                <button
                  onClick={() => void handleLoadBuiltin(BUILTIN_MODELS[0])}
                  disabled={modelStatus === 'loading'}
                  className="text-slate-400 underline underline-offset-2 hover:text-amber-300 cursor-pointer"
                >
                  Load COCO fallback (29 MB)
                </button>
              </p>
            </div>
          ) : (
            <div className="relative w-full flex items-center justify-center overflow-hidden">
              <div
                onClick={handleMediaClick}
                className={`relative inline-block max-w-full max-h-[520px] ${placePoleMode ? 'cursor-crosshair' : ''}`}
              >
                {mediaKind === 'image' ? (
                  <img
                    ref={imgRef}
                    src={mediaUrl}
                    alt="Uploaded test frame"
                    onLoad={() => {
                      if (modelStatus === 'ready') void runOnceOnImage();
                    }}
                    className="block max-h-[520px] max-w-full w-auto h-auto object-contain select-none"
                    draggable={false}
                  />
                ) : (
                  <video
                    ref={videoRef}
                    src={mediaKind === 'video' ? mediaUrl : undefined}
                    loop
                    muted
                    playsInline
                    autoPlay
                    className="block max-h-[520px] max-w-full w-auto h-auto object-contain select-none"
                  />
                )}

                {/* Ground-aligned streetlight pole pins + live glow directly on camera */}
                <div className="pointer-events-none absolute inset-0">
                  {uiPoles.map((p) => (
                    <div
                      key={p.id}
                      className="absolute -translate-x-1/2 -translate-y-1/2"
                      style={{ left: `${p.x * 100}%`, top: `${p.y * 100}%` }}
                    >
                      <div
                        className="rounded-full transition-opacity duration-200"
                        style={{
                          width: 96,
                          height: 96,
                          background: `radial-gradient(circle, rgba(251,191,36,${(p.dim * 0.55).toFixed(2)}) 0%, rgba(251,191,36,0) 70%)`,
                        }}
                      />
                      <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 flex flex-col items-center">
                        <span
                          className="w-3 h-3 rounded-full border-2 border-[#080b10]"
                          style={{ backgroundColor: p.dim > 0.25 ? '#fbbf24' : '#475569' }}
                        />
                        <span className="mt-0.5 px-1 bg-[#080b10]/85 font-mono text-[10px] text-amber-200 rounded leading-tight whitespace-nowrap">
                          {p.id} {Math.round(p.dim * 100)}%
                        </span>
                      </div>
                    </div>
                  ))}
                </div>

                {/* Live detection boxes */}
                <div className="pointer-events-none absolute inset-0">
                  {uiTracks.map((tr) => {
                    const b = tr.box;
                    const meta = CLASS_DISPLAY[tr.label] ?? { label: tr.label, color: '#fbbf24', targetDimPct: 78, leadSec: 2.0 };
                    const boxColor = tr.isParked ? '#64748b' : meta.color;
                    return (
                      <div
                        key={tr.id}
                        className="absolute border-2"
                        style={{
                          left: `${b.x1 * 100}%`,
                          top: `${b.y1 * 100}%`,
                          width: `${(b.x2 - b.x1) * 100}%`,
                          height: `${(b.y2 - b.y1) * 100}%`,
                          borderColor: boxColor,
                        }}
                      >
                        <div
                          className="absolute -top-5 left-0 px-1.5 py-0.5 text-[10.5px] font-mono font-semibold text-[#080b10] whitespace-nowrap leading-none"
                          style={{ backgroundColor: boxColor }}
                        >
                          #{tr.id} {meta.label}{' '}
                          {tr.label === 'person'
                            ? 'ON'
                            : tr.isParked
                              ? 'PARKED'
                              : `${Math.round(tr.confidence * 100)}%`}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {placePoleMode && (
                <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 bg-[#080b10]/90 border border-amber-400/50 px-3 py-1 rounded text-xs text-amber-200">
                  Click anywhere on the street to drop a lamp pole matching reality
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Live Synchronized Lamp Map */}
        <aside className="lg:col-span-4 bg-[#0b1017] p-4 flex flex-col justify-between gap-4">
          <div>
            <div className="flex items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="text-sm font-semibold text-white">Live Lamp Map</h3>
                <p className="text-[11px] text-slate-400">
                  Mirrors exact pole positions from the camera
                </p>
              </div>
              <div className="flex items-center gap-1">
                <button
                  onClick={handleResetPoles}
                  className="p-1.5 rounded border border-white/10 text-slate-400 hover:text-white hover:bg-white/5 cursor-pointer"
                  title="Reset default 3 poles"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={handleClearPoles}
                  className="p-1.5 rounded border border-white/10 text-slate-400 hover:text-red-300 hover:bg-white/5 cursor-pointer"
                  title="Clear all poles"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            {/* Padded top-down SVG map matching camera coordinates without label clipping */}
            <svg
              viewBox={`0 0 ${MAP_W} ${MAP_H}`}
              className="w-full h-auto rounded-lg border border-white/10 bg-[#070a0f] block"
            >
              {/* Subtle ground grid */}
              {[0.2, 0.4, 0.6, 0.8].map((gx) => (
                <line
                  key={gx}
                  x1={mapX(gx)}
                  y1={0}
                  x2={mapX(gx)}
                  y2={MAP_H}
                  stroke="rgba(255,255,255,0.05)"
                  strokeWidth="0.4"
                />
              ))}
              {[0.25, 0.5, 0.75].map((gy) => (
                <line
                  key={gy}
                  x1={0}
                  y1={mapY(gy)}
                  x2={MAP_W}
                  y2={mapY(gy)}
                  stroke="rgba(255,255,255,0.05)"
                  strokeWidth="0.4"
                />
              ))}

              {/* Streetlamp coverage & live brightness */}
              {uiPoles.map((p) => {
                const px = mapX(p.x);
                const py = mapY(p.y);
                const r = p.radius * 68;
                const lit = p.dim > 0.2;
                const anchor = p.x < 0.16 ? 'start' : p.x > 0.84 ? 'end' : 'middle';
                const labelY = p.y < 0.18 ? py + 6.2 : py - 3.6;
                return (
                  <g key={p.id}>
                    <circle
                      cx={px}
                      cy={py}
                      r={r}
                      fill={lit ? `rgba(251,191,36,${(0.08 + p.dim * 0.34).toFixed(2)})` : 'rgba(51,65,85,0.14)'}
                      stroke={lit ? 'rgba(251,191,36,0.75)' : 'rgba(100,116,139,0.45)'}
                      strokeWidth="0.6"
                      strokeDasharray={lit ? undefined : '2 1.5'}
                    />
                    <circle cx={px} cy={py} r="2.1" fill={lit ? '#fbbf24' : '#475569'} />
                    <text
                      x={px}
                      y={labelY}
                      textAnchor={anchor}
                      fill="#f8fafc"
                      fontSize="3.2"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {p.id} · {Math.round(p.dim * 100)}%
                    </text>
                  </g>
                );
              })}

              {/* Tracked moving / parked objects */}
              {uiTracks.map((tr) => {
                const tx = mapX(tr.x);
                const ty = mapY(tr.y);
                const col = tr.isParked ? '#64748b' : CLASS_DISPLAY[tr.label]?.color ?? '#fbbf24';
                const anchor = tr.x > 0.72 ? 'end' : 'start';
                const labelX = tr.x > 0.72 ? tx - 2.6 : tx + 2.6;
                return (
                  <g key={tr.id}>
                    {!tr.isParked && tr.speed >= MOVE_THRESHOLD && (
                      <line
                        x1={tx}
                        y1={ty}
                        x2={Math.max(4, Math.min(MAP_W - 4, tx + tr.vx * 30))}
                        y2={Math.max(4, Math.min(MAP_H - 4, ty + tr.vy * 22))}
                        stroke={col}
                        strokeWidth="0.9"
                      />
                    )}
                    <circle cx={tx} cy={ty} r="1.9" fill={col} />
                    <text
                      x={labelX}
                      y={ty + 1.1}
                      textAnchor={anchor}
                      fill={col}
                      fontSize="2.7"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      #{tr.id} {tr.isParked ? 'park' : tr.label === 'person' ? 'ped' : tr.label.slice(0, 3)}
                    </text>
                  </g>
                );
              })}

              {uiPoles.length === 0 && (
                <text x={MAP_W / 2} y={MAP_H / 2} textAnchor="middle" fill="#64748b" fontSize="3.4">
                  Enable &quot;Place Poles&quot; &amp; click video
                </text>
              )}
            </svg>

            {/* Per-pole live status bars */}
            <div className="mt-3 flex flex-col gap-2 max-h-[200px] overflow-auto pr-1">
              {uiPoles.map((p) => {
                const pct = Math.round(p.dim * 100);
                return (
                  <div key={p.id} className="rounded-lg border border-white/8 bg-[#0f151f] px-3 py-2 text-xs">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-white">{p.id}</span>
                      <span className={`font-mono tabular-nums ${pct > 25 ? 'text-amber-300' : 'text-slate-400'}`}>
                        {pct === 0 ? 'OFF' : `${pct}%`}
                      </span>
                      <button
                        onClick={() => handleRemovePole(p.id)}
                        className="text-slate-500 hover:text-red-300 text-[10px] cursor-pointer"
                        title={`Remove ${p.id}`}
                      >
                        ×
                      </button>
                    </div>
                    <div className="mt-1.5 h-1.5 w-full rounded bg-white/8 overflow-hidden">
                      <div
                        className="h-full rounded bg-amber-400 transition-all duration-150"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <div className="mt-1 text-[11px] text-slate-400 truncate">{p.reason}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <p className="text-[11px] text-slate-400 leading-relaxed border-t border-white/8 pt-3">
            <strong className="text-slate-200">Rule active:</strong> Cars, bikes &amp; scooters only light poles when moving — if stopped for <span className="font-mono text-amber-300">{parkedTimeout}s</span>, the pole turns <strong className="text-slate-200">OFF</strong>. Humans <strong className="text-emerald-300">always stay lit</strong>.
          </p>
        </aside>
      </div>

      {/* Bottom Summary Readout */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/8 bg-[#111722] px-5 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-400">
          <span className={modelStatus === 'ready' ? 'text-emerald-300 font-medium' : 'text-slate-300'}>
            {modelStatus === 'loading' ? 'Loading model…' : modelInfo}
          </span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <span>Labels: {labelsName}</span>
          {modelCached && (
            <>
              <span className="text-white/20" aria-hidden="true">·</span>
              <button
                onClick={() => void handleForgetModel()}
                className="text-slate-400 hover:text-red-300 underline underline-offset-2 cursor-pointer"
              >
                Clear saved model
              </button>
            </>
          )}
          {errorMsg && (
            <>
              <span className="text-white/20" aria-hidden="true">·</span>
              <span className="text-red-400">{errorMsg}</span>
            </>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono tabular-nums text-slate-300">
          <span>{uiTracks.length} tracked</span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <span>{uiTracks.filter((t) => t.isParked).length} parked (ignored)</span>
          {latencyMs > 0 && (
            <>
              <span className="text-white/20" aria-hidden="true">·</span>
              <span>{latencyMs.toFixed(0)} ms</span>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
