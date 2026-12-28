import React, { useEffect, useRef, useState } from 'react';
import { Camera, ChevronLeft, ChevronRight, Clock, MapPin, Pause, Play, RotateCcw, Trash2, Upload } from 'lucide-react';
import { CLASS_DISPLAY } from '../data/lighting';
import { clearCachedModel, loadCachedModel, saveCachedModel } from '../utils/modelCache';
import {
  BUILTIN_MODELS,
  BrowserDetection,
  BrowserRfDetrRunner,
  downloadModelWithProgress,
} from '../utils/onnxRunner';

interface PolePreset {
  id: string;
  x: number;
  y: number;
}

interface PlacedPole {
  id: string;
  x: number;
  y: number;
  dim: number;
  targetDim: number;
  reason: string;
  lastActiveSec: number;
}

interface TrackedObj {
  id: number;
  label: string;
  x: number;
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

interface ScenePreset {
  id: string;
  label: string;
  kind: 'image' | 'video';
  url: string;
  aspect: number; // width / height
  poles: PolePreset[];
}

const DEFAULT_POLES: PolePreset[] = [
  { id: 'P1', x: 0.22, y: 0.72 },
  { id: 'P2', x: 0.5, y: 0.66 },
  { id: 'P3', x: 0.78, y: 0.72 },
];

interface CctvClip {
  index: number;
  id: string;
  label: string;
  timestamp: string;
  url: string;
}

const ARCHIVE_DEFAULT_POLES: PolePreset[] = [
  { id: 'P1', x: 0.24, y: 0.72 },
  { id: 'P2', x: 0.52, y: 0.58 },
  { id: 'P3', x: 0.78, y: 0.68 },
  { id: 'P4', x: 0.42, y: 0.84 },
];

const SCENE_VIDEOS_BASE =
  'https://huggingface.co/datasets/parsafaramarzi/Small-Crowd-and-Traffic-Video-Footages/resolve/main/';

const SCENE_VIDEOS: (ScenePreset & { tag: string })[] = [
  {
    id: 'night-walkers',
    label: 'Night Walkers',
    tag: 'Pedestrians',
    kind: 'video',
    url: `${SCENE_VIDEOS_BASE}crowd04.mp4`,
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.2, y: 0.72 },
      { id: 'P2', x: 0.44, y: 0.78 },
      { id: 'P3', x: 0.62, y: 0.74 },
      { id: 'P4', x: 0.82, y: 0.74 },
      { id: 'P5', x: 0.5, y: 0.62 },
    ],
  },
  {
    id: 'square-mixed',
    label: 'Square (Mixed)',
    tag: 'People + Cars',
    kind: 'video',
    url: `${SCENE_VIDEOS_BASE}crowd06.mp4`,
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.24, y: 0.74 },
      { id: 'P2', x: 0.52, y: 0.76 },
      { id: 'P3', x: 0.74, y: 0.74 },
      { id: 'P4', x: 0.26, y: 0.45 },
      { id: 'P5', x: 0.6, y: 0.44 },
    ],
  },
  {
    id: 'street-sidewalk',
    label: 'Street + Sidewalk',
    tag: 'Cars + Walkers',
    kind: 'video',
    url: `${SCENE_VIDEOS_BASE}cartraffic04.mp4`,
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.14, y: 0.72 },
      { id: 'P2', x: 0.34, y: 0.88 },
      { id: 'P3', x: 0.44, y: 0.64 },
      { id: 'P4', x: 0.66, y: 0.72 },
      { id: 'P5', x: 0.82, y: 0.78 },
    ],
  },
  {
    id: 'plaza-overhead',
    label: 'Plaza Overhead',
    tag: 'Pedestrians',
    kind: 'video',
    url: `${SCENE_VIDEOS_BASE}crowd05.mp4`,
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.2, y: 0.36 },
      { id: 'P2', x: 0.5, y: 0.32 },
      { id: 'P3', x: 0.8, y: 0.38 },
      { id: 'P4', x: 0.3, y: 0.72 },
      { id: 'P5', x: 0.68, y: 0.74 },
    ],
  },
  {
    id: 'fast-highway',
    label: 'Fast Highway',
    tag: 'High-speed Cars',
    kind: 'video',
    url: `${SCENE_VIDEOS_BASE}cartraffic03.mp4`,
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.32, y: 0.36 },
      { id: 'P2', x: 0.22, y: 0.62 },
      { id: 'P3', x: 0.58, y: 0.34 },
      { id: 'P4', x: 0.68, y: 0.58 },
      { id: 'P5', x: 0.78, y: 0.82 },
    ],
  },
];

const SAMPLE_SCENES: ScenePreset[] = [
  {
    id: 'crosswalk',
    label: 'Night Crosswalk',
    kind: 'image',
    url: '/src/assets/images/gallery_crosswalk_night_1798377042395.jpg',
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.2, y: 0.5 },
      { id: 'P2', x: 0.52, y: 0.42 },
      { id: 'P3', x: 0.91, y: 0.46 },
      { id: 'P4', x: 0.3, y: 0.72 },
      { id: 'P5', x: 0.84, y: 0.7 },
    ],
  },
  {
    id: 'avenue',
    label: 'Night Avenue',
    kind: 'image',
    url: '/src/assets/images/gallery_avenue_traffic_1798377041939.jpg',
    aspect: 16 / 9,
    poles: [
      { id: 'P1', x: 0.255, y: 0.735 },
      { id: 'P2', x: 0.752, y: 0.585 },
      { id: 'P3', x: 0.303, y: 0.365 },
      { id: 'P4', x: 0.56, y: 0.445 },
      { id: 'P5', x: 0.371, y: 0.32 },
    ],
  },
];

const DEFAULT_R2_LABELS_URL =
  'https://pub-faa3f6c010734cf69fdf999760c3566f.r2.dev/labels_coco.json';
const DEFAULT_CUSTOM_MODEL_SIZE_BYTES = 115506412;
const UI_COMMIT_INTERVAL_MS = 50; // ~20 fps smooth pole dimming & instant box updates
const INFERENCE_TIMEOUT_MS = 10000;

const MOVE_THRESHOLD = 0.012;
const BASE_FLOOR_DIM = 0.08;
const MIN_VIDEO_HITS = 1;
const DEFAULT_POLE_RADIUS = 0.1;

function isFastVehicle(label: string): boolean {
  return label === 'car' || label === 'truck' || label === 'bus' || label === 'motorcycle';
}

function getLookaheadSec(label: string): number {
  if (isFastVehicle(label)) return 2.2;
  if (label === 'bicycle' || label === 'scooter') return 1.3;
  return 0.55;
}

function getMaxLeadDist(label: string): number {
  if (isFastVehicle(label)) return 0.42;
  if (label === 'bicycle' || label === 'scooter') return 0.24;
  return 0.1;
}

// Perspective-scaled elliptical ground footprint (smaller & flatter near the horizon, wider near the bottom)
function getPoleEllipse(y: number, baseRadius: number, aspect: number): { rx: number; ry: number; depth: number } {
  const depth = 0.42 + Math.max(0, Math.min(1, y)) * 0.72;
  const rx = baseRadius * depth;
  const squash = 0.34 + Math.max(0, Math.min(1, y)) * 0.24;
  const ry = rx * squash * aspect;
  return { rx, ry, depth };
}

// Computes the forward prediction ray [now -> pred] capped to physically sensible screen distances
function getForwardRay(tr: TrackedObj): { px: number; py: number; leadSec: number } {
  if (tr.isParked || tr.speed < MOVE_THRESHOLD) {
    return { px: tr.x, py: tr.y, leadSec: 0 };
  }
  const leadSec = getLookaheadSec(tr.label);
  const maxDist = getMaxLeadDist(tr.label);
  let dx = tr.vx * leadSec;
  let dy = tr.vy * leadSec;
  const len = Math.hypot(dx, dy);
  if (len > maxDist && len > 1e-5) {
    const s = maxDist / len;
    dx *= s;
    dy *= s;
  }
  return {
    px: Math.max(0, Math.min(1, tr.x + dx)),
    py: Math.max(0, Math.min(1, tr.y + dy)),
    leadSec,
  };
}

// Closest normalized distance from a ray segment (ax,ay)->(bx,by) to a pole ellipse centered at (cx,cy)
function segmentToEllipseDist(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  cx: number,
  cy: number,
  rx: number,
  ry: number
): { dist: number; t: number } {
  const u1 = (ax - cx) / Math.max(1e-4, rx);
  const v1 = (ay - cy) / Math.max(1e-4, ry);
  const u2 = (bx - cx) / Math.max(1e-4, rx);
  const v2 = (by - cy) / Math.max(1e-4, ry);
  const du = u2 - u1;
  const dv = v2 - v1;
  const segLenSq = du * du + dv * dv;
  const t = segLenSq > 1e-6 ? Math.max(0, Math.min(1, -(u1 * du + v1 * dv) / segLenSq)) : 0;
  const cu = u1 + t * du;
  const cv = v1 + t * dv;
  return { dist: Math.hypot(cu, cv), t };
}

function buildPoles(presets: PolePreset[]): PlacedPole[] {
  return presets.map((p) => ({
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
  const inferTimerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const streamRef = useRef<MediaStream | null>(null);
  const mediaUrlRef = useRef<string | null>(null);
  const tracksRef = useRef<TrackedObj[]>([]);
  const nextTrackIdRef = useRef(1);
  const polesRef = useRef<PlacedPole[]>(buildPoles(DEFAULT_POLES));
  const activePresetPolesRef = useRef<PolePreset[]>(DEFAULT_POLES);
  const clockRef = useRef(0);
  const lastFrameTimeRef = useRef(performance.now());
  const lastUiCommitRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const latencyRef = useRef(0);
  const lastBoxesRef = useRef<BrowserDetection[]>([]);
  const imageSettledRef = useRef(false);

  const [modelStatus, setModelStatus] = useState<'loading' | 'ready' | 'error'>('loading');
  const [selectedModelId, setSelectedModelId] = useState<string>(BUILTIN_MODELS[0].id);
  const [downloadProgress, setDownloadProgress] = useState<{ loadedMb: number; totalMb: number } | null>(null);
  const [mediaKind, setMediaKind] = useState<'none' | 'image' | 'video' | 'webcam'>('none');
  const [mediaUrl, setMediaUrl] = useState<string>('');
  const [activeSceneId, setActiveSceneId] = useState<string | null>(null);
  const [frameAspect, setFrameAspect] = useState<number>(16 / 9);
  const [playing, setPlaying] = useState(true);
  const [conf, setConf] = useState(0.4);
  const [parkedTimeout, setParkedTimeout] = useState(6);
  const [poleRadius, setPoleRadius] = useState(DEFAULT_POLE_RADIUS);
  const [placePoleMode, setPlacePoleMode] = useState(false);

  const [uiTracks, setUiTracks] = useState<TrackedObj[]>([]);
  const [uiPoles, setUiPoles] = useState<PlacedPole[]>(() => buildPoles(DEFAULT_POLES));
  const [latencyMs, setLatencyMs] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [archiveClips, setArchiveClips] = useState<CctvClip[]>([]);
  const [archiveIndex, setArchiveIndex] = useState<number>(0);
  const [archiveLoading, setArchiveLoading] = useState<boolean>(false);

  const confRef = useRef(conf);
  confRef.current = conf;
  const parkedTimeoutRef = useRef(parkedTimeout);
  parkedTimeoutRef.current = parkedTimeout;
  const poleRadiusRef = useRef(poleRadius);
  poleRadiusRef.current = poleRadius;
  const frameAspectRef = useRef(frameAspect);
  frameAspectRef.current = frameAspect;
  const playingRef = useRef(playing);
  playingRef.current = playing;

  const updateTracks = (detections: BrowserDetection[], isStaticImage = false) => {
    const now = clockRef.current;

    if (isStaticImage) {
      tracksRef.current = detections.map((det, idx) => ({
        id: idx + 1,
        label: det.label,
        x: (det.x1 + det.x2) * 0.5,
        y: det.y2,
        vx: 0,
        vy: 0,
        speed: 0,
        confidence: det.confidence,
        hits: MIN_VIDEO_HITS,
        lastSeenSec: now,
        lastMovedSec: now,
        stationarySec: 0,
        isParked: false,
        box: det,
      }));
      return;
    }

    const tracks = tracksRef.current;
    const matched = new Set<number>();

    for (const det of detections) {
      const fx = (det.x1 + det.x2) * 0.5;
      const fy = det.y2;

      let best: TrackedObj | null = null;
      let bestDist = 0.24;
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
          hits: 1,
          lastSeenSec: now,
          lastMovedSec: now,
          stationarySec: 0,
          isParked: false,
          box: det,
        });
      } else {
        const ageDt = Math.max(0.05, now - best.lastSeenSec);
        const rawVx = (fx - best.x) / ageDt;
        const rawVy = (fy - best.y) / ageDt;
        const instVx = Math.max(-1.8, Math.min(1.8, rawVx));
        const instVy = Math.max(-1.4, Math.min(1.4, rawVy));
        best.vx = best.vx * 0.35 + instVx * 0.65;
        best.vy = best.vy * 0.35 + instVy * 0.65;
        best.speed = Math.hypot(best.vx, best.vy);
        best.x = fx;
        best.y = fy;
        best.confidence = det.confidence;
        best.hits = Math.min(999, best.hits + 1);
        best.lastSeenSec = now;
        best.box = det;

        if (best.speed >= MOVE_THRESHOLD) {
          best.lastMovedSec = now;
        }
        best.stationarySec = Math.max(0, now - best.lastMovedSec);
        best.isParked = best.label !== 'person' && best.stationarySec >= parkedTimeoutRef.current;
        matched.add(best.id);
      }
    }
  };

  const stepPoles = (dt: number, isStaticImage = false, forceCommit = false): boolean => {
    clockRef.current += dt;
    const now = clockRef.current;
    const radius = poleRadiusRef.current;
    const aspect = frameAspectRef.current;

    if (!isStaticImage) {
      tracksRef.current = tracksRef.current.filter((t) => now - t.lastSeenSec <= 0.85);
    }
    const confirmed = tracksRef.current.filter((t) => isStaticImage || t.hits >= MIN_VIDEO_HITS);
    let anyChanging = false;

    const nextPoles = polesRef.current.map((pole) => {
      let target = 0;
      let reason = 'Off — empty';
      let holdSec = 1.6;
      const { rx, ry } = getPoleEllipse(pole.y, radius, aspect);

      for (const tr of confirmed) {
        const ray = isStaticImage ? { px: tr.x, py: tr.y, leadSec: 0 } : getForwardRay(tr);
        const hit = segmentToEllipseDist(tr.x, tr.y, ray.px, ray.py, pole.x, pole.y, rx, ry);
        if (hit.dist > 1.0) continue;

        const isAhead = !isStaticImage && hit.t > 0.16 && tr.speed >= MOVE_THRESHOLD;
        const etaSec = isAhead ? (hit.t * ray.leadSec).toFixed(1) : null;

        if (tr.label === 'person') {
          if (0.82 >= target) {
            target = 0.82;
            holdSec = 2.4;
            reason = etaSec ? `Person #${tr.id} ahead · ${etaSec}s` : `Person #${tr.id} — ON`;
          }
          pole.lastActiveSec = now;
        } else if (isStaticImage) {
          const dimVal = CLASS_DISPLAY[tr.label] ? CLASS_DISPLAY[tr.label].targetDimPct / 100 : 0.9;
          if (dimVal > target) {
            target = dimVal;
            reason = `${CLASS_DISPLAY[tr.label]?.label ?? tr.label} #${tr.id}`;
          }
          pole.lastActiveSec = now;
        } else if (tr.isParked) {
          if (reason === 'Off — empty') {
            reason = `Parked ${tr.label} — OFF`;
          }
        } else if (tr.speed >= MOVE_THRESHOLD || tr.stationarySec < 2.2) {
          const dimVal = CLASS_DISPLAY[tr.label] ? CLASS_DISPLAY[tr.label].targetDimPct / 100 : 0.95;
          if (dimVal > target) {
            target = dimVal;
            holdSec = 1.6;
            const pretty = CLASS_DISPLAY[tr.label]?.label ?? tr.label;
            reason = etaSec ? `${pretty} #${tr.id} ahead · ${etaSec}s` : `${pretty} #${tr.id} passing`;
          }
          pole.lastActiveSec = now;
        } else if (reason === 'Off — empty') {
          const left = Math.max(0, parkedTimeoutRef.current - tr.stationarySec);
          target = BASE_FLOOR_DIM;
          reason = `Stopped ${tr.label} (${left.toFixed(0)}s)`;
        }
      }

      if (target === 0 && now - pole.lastActiveSec < holdSec) {
        target = 0.3 * (1 - (now - pole.lastActiveSec) / holdSec);
        reason = 'Fading down';
        anyChanging = true;
      }

      const maxUp = 9.0 * dt;
      const maxDown = 0.85 * dt;
      const diff = target - pole.dim;
      const dim = diff > 0 ? pole.dim + Math.min(diff, maxUp) : pole.dim + Math.max(diff, -maxDown);
      if (Math.abs(diff) > 0.004 || reason !== pole.reason) {
        anyChanging = true;
      }

      return {
        ...pole,
        dim: Math.max(0, Math.min(1, dim)),
        targetDim: target,
        reason,
      };
    });

    polesRef.current = nextPoles;

    const nowMs = performance.now();
    if (forceCommit || nowMs - lastUiCommitRef.current >= UI_COMMIT_INTERVAL_MS) {
      lastUiCommitRef.current = nowMs;
      setUiTracks(confirmed.map((t) => ({ ...t })));
      setUiPoles(nextPoles);
      if (!isStaticImage && latencyRef.current > 0) {
        setLatencyMs(latencyRef.current);
      }
    }

    return anyChanging;
  };

  useEffect(() => {
    const runner = runnerRef.current ?? new BrowserRfDetrRunner();
    runnerRef.current = runner;
    let cancelled = false;

    const loadModel = async () => {
      const customModelUrl = (import.meta.env.VITE_DEFAULT_MODEL_URL as string | undefined)?.trim();
      const customLabelsUrl = (import.meta.env.VITE_DEFAULT_LABELS_URL as string | undefined)?.trim();
      const builtinSpec =
        BUILTIN_MODELS.find((m) => m.id === selectedModelId) ?? BUILTIN_MODELS[0];

      const useCustom = Boolean(customModelUrl) && selectedModelId === BUILTIN_MODELS[0].id;
      const modelUrl = useCustom ? customModelUrl! : builtinSpec.url;
      const labelsUrl = useCustom ? customLabelsUrl || DEFAULT_R2_LABELS_URL : '';
      const expectedName = useCustom
        ? modelUrl.split('/').pop()?.split('?')[0] || 'rfdetr-coco.onnx'
        : builtinSpec.filename;
      const approxBytes = useCustom
        ? DEFAULT_CUSTOM_MODEL_SIZE_BYTES
        : Math.round(builtinSpec.approxMb * 1048576);
      const arch = useCustom ? 'rfdetr' : builtinSpec.arch;
      const normalize = useCustom ? true : builtinSpec.normalize;
      const defaultInputSize = useCustom ? 384 : builtinSpec.inputSize;
      const preferWasm = true;

      setErrorMsg('');
      setModelStatus('loading');
      setDownloadProgress(null);

      if (labelsUrl) {
        try {
          const lRes = await fetch(labelsUrl);
          if (lRes.ok) {
            const lJson = (await lRes.json()) as Record<string, string>;
            runner.setLabels(lJson);
          }
        } catch {
          // Built-in COCO mapping already matches default labels
        }
      } else {
        runner.setLabels(null);
      }

      const cached = await loadCachedModel();
      if (cancelled) return;

      const cacheMatches =
        cached &&
        (useCustom
          ? cached.source === 'url' && cached.name === expectedName
          : cached.source === 'builtin' && cached.modelId === builtinSpec.id);

      if (cacheMatches && cached) {
        try {
          await runner.load(cached.buffer, cached.name, {
            arch,
            normalize,
            defaultInputSize: cached.defaultInputSize || defaultInputSize,
            preferWasm,
          });
          if (cancelled) return;
          setModelStatus('ready');
          return;
        } catch {
          await clearCachedModel();
        }
      }

      try {
        const buf = await downloadModelWithProgress(modelUrl, approxBytes, (loaded, total) => {
          if (!cancelled) {
            setDownloadProgress({ loadedMb: loaded / 1048576, totalMb: total / 1048576 });
          }
        });
        if (cancelled) return;
        const info = await runner.load(buf, expectedName, {
          arch,
          normalize,
          defaultInputSize,
          preferWasm,
        });
        if (cancelled) return;
        // Mark ready immediately before caching in IndexedDB so startup feels instant
        setDownloadProgress(null);
        setModelStatus('ready');
        void saveCachedModel({
          name: expectedName,
          sizeBytes: buf.byteLength,
          normalize,
          defaultInputSize: info.inputSize,
          preferWasm,
          source: useCustom ? 'url' : 'builtin',
          modelId: useCustom ? undefined : builtinSpec.id,
          buffer: buf,
        });
      } catch (err) {
        if (!cancelled) {
          setDownloadProgress(null);
          setModelStatus('error');
          setErrorMsg(
            err instanceof Error
              ? err.message
              : 'Could not load the detector right now. Please refresh to try again.'
          );
        }
      }
    };

    void loadModel();

    return () => {
      cancelled = true;
    };
  }, [selectedModelId]);

  useEffect(() => {
    return () => {
      cancelAnimationFrame(rafRef.current);
      if (inferTimerRef.current !== null) {
        window.clearTimeout(inferTimerRef.current);
        inferTimerRef.current = null;
      }
      if (streamRef.current) streamRef.current.getTracks().forEach((t) => t.stop());
      if (mediaUrlRef.current) URL.revokeObjectURL(mediaUrlRef.current);
      runnerRef.current?.dispose();
      runnerRef.current = null;
    };
  }, []);

  // Pole smoothing & UI sync loop (never blocked by ML inference)
  useEffect(() => {
    cancelAnimationFrame(rafRef.current);
    if (mediaKind === 'none') return;

    let active = true;
    lastFrameTimeRef.current = performance.now();
    imageSettledRef.current = false;

    const tick = () => {
      if (!active) return;
      const nowMs = performance.now();
      const dt = Math.min(0.25, Math.max(0.016, (nowMs - lastFrameTimeRef.current) / 1000));
      lastFrameTimeRef.current = nowMs;

      if ((mediaKind === 'video' || mediaKind === 'webcam') && modelStatus === 'ready') {
        stepPoles(dt, false);
      } else if (mediaKind === 'image' && modelStatus === 'ready' && !imageSettledRef.current) {
        const changing = stepPoles(dt, true);
        if (!changing) {
          imageSettledRef.current = true;
        }
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      active = false;
      cancelAnimationFrame(rafRef.current);
    };
  }, [mediaKind, modelStatus]);

  // Separate self-healing ML inference loop with adaptive yield so video & UI never freeze
  useEffect(() => {
    if (inferTimerRef.current !== null) {
      window.clearTimeout(inferTimerRef.current);
      inferTimerRef.current = null;
    }
    if ((mediaKind !== 'video' && mediaKind !== 'webcam') || modelStatus !== 'ready') {
      return;
    }

    let active = true;
    let consecutiveErrors = 0;
    lastVideoTimeRef.current = -1;

    const scheduleNext = (delayMs: number) => {
      if (!active) return;
      inferTimerRef.current = window.setTimeout(() => {
        void runInference();
      }, delayMs);
    };

    const runInference = async () => {
      if (!active) return;
      const vid = videoRef.current;
      const runner = runnerRef.current;

      if (
        !vid ||
        !runner ||
        vid.readyState < 2 ||
        vid.paused ||
        vid.videoWidth <= 0 ||
        vid.videoHeight <= 0 ||
        busyRef.current
      ) {
        scheduleNext(60);
        return;
      }

      // Skip re-running inference on the exact same decoded video frame
      if (mediaKind === 'video' && vid.currentTime === lastVideoTimeRef.current) {
        scheduleNext(25);
        return;
      }
      lastVideoTimeRef.current = vid.currentTime;

      busyRef.current = true;
      const startedAt = performance.now();
      let timeoutId: number | undefined;

      try {
        const res = await Promise.race([
          runner.detect(vid, confRef.current),
          new Promise<never>((_, reject) => {
            timeoutId = window.setTimeout(
              () => reject(new Error('Inference timeout')),
              INFERENCE_TIMEOUT_MS
            );
          }),
        ]);
        if (timeoutId !== undefined) window.clearTimeout(timeoutId);
        if (!active) return;

        consecutiveErrors = 0;
        lastBoxesRef.current = res.boxes;
        latencyRef.current = res.latencyMs;
        updateTracks(res.boxes, false);
        stepPoles(0.016, false, true);
      } catch {
        if (timeoutId !== undefined) window.clearTimeout(timeoutId);
        consecutiveErrors += 1;
        if (active && consecutiveErrors >= 3) {
          setErrorMsg('Detector paused briefly to recover — still running.');
        }
      } finally {
        busyRef.current = false;
      }

      const elapsedMs = performance.now() - startedAt;
      // Inference already runs in a Web Worker, so yield only briefly between frames for maximum reaction speed
      const yieldMs =
        consecutiveErrors > 0
          ? Math.min(1500, 300 * consecutiveErrors)
          : Math.max(12, Math.min(35, Math.round(elapsedMs * 0.08)));
      scheduleNext(yieldMs);
    };

    scheduleNext(16);

    return () => {
      active = false;
      if (inferTimerRef.current !== null) {
        window.clearTimeout(inferTimerRef.current);
        inferTimerRef.current = null;
      }
    };
  }, [mediaKind, modelStatus]);

  // Attach webcam MediaStream reliably after the <video> element mounts
  useEffect(() => {
    if (mediaKind !== 'webcam') return;
    const vid = videoRef.current;
    const stream = streamRef.current;
    if (!vid || !stream) return;

    vid.srcObject = stream;
    void vid.play().catch(() => {});

    return () => {
      if (vid.srcObject === stream) {
        vid.srcObject = null;
      }
    };
  }, [mediaKind]);

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
  };

  const applyPoles = (presets: PolePreset[]) => {
    activePresetPolesRef.current = presets;
    const built = buildPoles(presets);
    polesRef.current = built;
    setUiPoles(built);
  };

  const runOnceOnImage = async () => {
    if (!runnerRef.current || !imgRef.current || !runnerRef.current.modelName) return;
    const res = await runnerRef.current.detect(imgRef.current, confRef.current);
    lastBoxesRef.current = res.boxes;
    latencyRef.current = res.latencyMs;
    setLatencyMs(res.latencyMs);
    updateTracks(res.boxes, true);
    imageSettledRef.current = false;
    stepPoles(0.05, true, true);
  };

  useEffect(() => {
    if (mediaKind === 'image' && modelStatus === 'ready' && imgRef.current?.complete) {
      void runOnceOnImage();
    }
  }, [conf, modelStatus]);

  const handleUploadMedia = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    stopWebcam();
    setErrorMsg('');
    setActiveSceneId(null);
    tracksRef.current = [];
    lastBoxesRef.current = [];
    lastVideoTimeRef.current = -1;
    imageSettledRef.current = false;
    setUiTracks([]);
    applyPoles(DEFAULT_POLES);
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

  const handleSelectScene = (scene: ScenePreset) => {
    stopWebcam();
    setErrorMsg('');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    lastVideoTimeRef.current = -1;
    imageSettledRef.current = false;
    latencyRef.current = 0;
    setLatencyMs(0);
    setUiTracks([]);
    setActiveSceneId(scene.id);
    setFrameAspect(scene.aspect);
    applyPoles(scene.poles);
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }
    if (scene.kind === 'video') {
      setMediaUrl(scene.url);
      setMediaKind('video');
      setPlaying(true);
    } else {
      setMediaUrl(scene.url);
      setMediaKind('image');
    }
  };

  const openArchiveClip = (clips: CctvClip[], index: number) => {
    const safeIdx = ((index % clips.length) + clips.length) % clips.length;
    const clip = clips[safeIdx];
    if (!clip) return;
    setArchiveIndex(safeIdx);
    lastVideoTimeRef.current = -1;
    setErrorMsg('');
    setMediaUrl(clip.url);
    setMediaKind('video');
    setPlaying(true);
  };

  const handleOpenRecordedArchive = async (startIndex = 0) => {
    stopWebcam();
    setErrorMsg('');
    tracksRef.current = [];
    lastBoxesRef.current = [];
    lastVideoTimeRef.current = -1;
    imageSettledRef.current = false;
    latencyRef.current = 0;
    setLatencyMs(0);
    setUiTracks([]);
    setActiveSceneId('cctv-archive');
    setFrameAspect(16 / 9);
    applyPoles(ARCHIVE_DEFAULT_POLES);
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }

    if (archiveClips.length > 0) {
      openArchiveClip(archiveClips, startIndex);
      return;
    }

    setArchiveLoading(true);
    try {
      const res = await fetch('/api/cctv-archive');
      if (!res.ok) throw new Error('Could not load CCTV archive list.');
      const data = (await res.json()) as { clips?: CctvClip[] };
      const clips = data.clips ?? [];
      if (clips.length === 0) throw new Error('No recorded CCTV clips found.');
      setArchiveClips(clips);
      openArchiveClip(clips, startIndex);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not load recorded CCTV archive.');
    } finally {
      setArchiveLoading(false);
    }
  };

  const handleStartWebcam = async () => {
    setErrorMsg('');
    setActiveSceneId(null);
    tracksRef.current = [];
    lastBoxesRef.current = [];
    latencyRef.current = 0;
    setLatencyMs(0);
    setUiTracks([]);
    applyPoles(DEFAULT_POLES);
    if (mediaUrlRef.current) {
      URL.revokeObjectURL(mediaUrlRef.current);
      mediaUrlRef.current = null;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
      });
      streamRef.current = stream;
      setFrameAspect(16 / 9);
      lastVideoTimeRef.current = -1;
      setMediaKind('webcam');
      setPlaying(true);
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
    setErrorMsg('');
    setMediaUrl('');
    setMediaKind('none');
    setActiveSceneId(null);
    tracksRef.current = [];
    lastBoxesRef.current = [];
    lastVideoTimeRef.current = -1;
    imageSettledRef.current = false;
    latencyRef.current = 0;
    setUiTracks([]);
    setLatencyMs(0);
    applyPoles(DEFAULT_POLES);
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
    const x = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0.06, Math.min(0.97, (e.clientY - rect.top) / rect.height));
    const nextIdx = polesRef.current.length + 1;
    const newPole: PlacedPole = {
      id: `P${nextIdx}`,
      x,
      y,
      dim: 0,
      targetDim: 0,
      reason: 'Off — empty',
      lastActiveSec: -999,
    };
    polesRef.current = [...polesRef.current, newPole];
    setUiPoles([...polesRef.current]);
  };

  const handleResetPoles = () => {
    const fresh = buildPoles(activePresetPolesRef.current);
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

  // Map coordinate space matches the exact aspect ratio of the active camera view (1:1 pole alignment)
  const mapW = 100;
  const mapH = Math.max(40, Math.min(100, Math.round((100 / frameAspect) * 10) / 10));

  return (
    <div className="mt-10 overflow-hidden rounded-xl border border-white/10 bg-[#0d121a]">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-white/8 bg-[#111722] px-5 py-3.5">
        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-3.5 py-2 text-xs font-semibold text-[#080b10] transition-colors hover:bg-amber-400 cursor-pointer whitespace-nowrap shrink-0">
            <Upload className="h-3.5 w-3.5" />
            <span>Photo / Video</span>
            <input type="file" accept="image/*,video/*" onChange={handleUploadMedia} className="hidden" />
          </label>

          <button
            onClick={handleStartWebcam}
            className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-3 py-2 text-xs font-medium text-slate-200 transition-colors hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Camera className="h-3.5 w-3.5 text-emerald-400" />
            <span>Webcam</span>
          </button>

          <button
            onClick={() => void handleOpenRecordedArchive(0)}
            disabled={archiveLoading}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 disabled:opacity-60 ${
              activeSceneId === 'cctv-archive'
                ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                : 'bg-white/5 border-white/12 text-slate-200 hover:bg-white/10'
            }`}
          >
            <Clock className="h-3.5 w-3.5 text-amber-400" />
            <span>{archiveLoading ? 'Loading CCTV…' : 'Recorded CCTV (2h+)'}</span>
          </button>

          <button
            onClick={() => setPlacePoleMode((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-2 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
              placePoleMode
                ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                : 'bg-white/5 border-white/12 text-slate-200 hover:bg-white/10'
            }`}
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
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
          <label className="flex items-center gap-2 whitespace-nowrap">
            <span>Conf</span>
            <input
              type="range"
              min={0.25}
              max={0.9}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(Number(e.target.value))}
              className="w-16 accent-amber-500 cursor-pointer"
            />
            <span className="font-mono tabular-nums text-white w-8 text-right">{Math.round(conf * 100)}%</span>
          </label>
          <label className="flex items-center gap-2 whitespace-nowrap" title="Adjust ground light pool size for all poles">
            <span>Pool Size</span>
            <input
              type="range"
              min={0.04}
              max={0.24}
              step={0.01}
              value={poleRadius}
              onChange={(e) => setPoleRadius(Number(e.target.value))}
              className="w-16 accent-amber-500 cursor-pointer"
            />
            <span className="font-mono tabular-nums text-amber-300 w-8 text-right">{Math.round(poleRadius * 100)}%</span>
          </label>
          <label className="flex items-center gap-2 whitespace-nowrap">
            <span>Park Off</span>
            <input
              type="range"
              min={3}
              max={25}
              step={1}
              value={parkedTimeout}
              onChange={(e) => setParkedTimeout(Number(e.target.value))}
              className="w-16 accent-amber-500 cursor-pointer"
            />
            <span className="font-mono tabular-nums text-slate-200 w-6 text-right">{parkedTimeout}s</span>
          </label>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-1.5 border-b border-white/8 bg-[#0b1017] px-5 py-2 text-xs">
        <span className="text-slate-500 mr-1.5">Scenes:</span>
        {SCENE_VIDEOS.map((vid) => {
          const active = activeSceneId === vid.id;
          return (
            <button
              key={vid.id}
              onClick={() => handleSelectScene(vid)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 transition-colors cursor-pointer whitespace-nowrap ${
                active
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-200 font-medium'
                  : 'bg-white/5 border-white/10 text-slate-300 hover:text-white hover:bg-white/10'
              }`}
              title={vid.tag}
            >
              <span>{vid.label}</span>
              <span className={`text-[10px] ${active ? 'text-amber-300/80' : 'text-slate-500'}`}>{vid.tag}</span>
            </button>
          );
        })}
        <button
          onClick={() => void handleOpenRecordedArchive(0)}
          disabled={archiveLoading}
          className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 transition-colors cursor-pointer whitespace-nowrap disabled:opacity-60 ${
            activeSceneId === 'cctv-archive'
              ? 'bg-amber-500/20 border-amber-400/50 text-amber-200 font-medium'
              : 'bg-white/5 border-white/10 text-slate-300 hover:text-white hover:bg-white/10'
          }`}
        >
          <span>Roundabout 2h+</span>
          <span className={`text-[10px] ${activeSceneId === 'cctv-archive' ? 'text-amber-300/80' : 'text-slate-500'}`}>CCTV</span>
        </button>
      </div>

      {downloadProgress && (
        <div className="border-b border-white/8 bg-[#0b1017] px-5 py-2.5">
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-300 mb-1">
            <span>Preparing detector…</span>
            <span>{dlPct}%</span>
          </div>
          <div className="h-1.5 w-full rounded bg-white/10 overflow-hidden">
            <div className="h-full bg-amber-400 transition-all duration-150" style={{ width: `${dlPct}%` }} />
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12">
        <div className="lg:col-span-8 relative bg-[#070a0f] min-h-[420px] flex items-center justify-center border-b lg:border-b-0 lg:border-r border-white/8">
          {mediaKind === 'none' ? (
            <div className="px-6 py-14 text-center max-w-md">
              <p className="text-lg font-semibold text-white">Try LumenPath live</p>
              <p className="mt-2 text-sm text-slate-400 leading-relaxed">
                Pick a pedestrian, mixed-traffic, highway, or 2h+ CCTV scene to watch forward-projected lighting react faster for vehicles than walkers.
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                <button
                  onClick={() => handleSelectScene(SCENE_VIDEOS[0])}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-amber-500 px-4 py-2.5 text-xs font-semibold text-[#080b10] hover:bg-amber-400 cursor-pointer"
                >
                  <Play className="h-3.5 w-3.5" />
                  <span>Watch Night Walkers</span>
                </button>
                <button
                  onClick={() => handleSelectScene(SCENE_VIDEOS[2])}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-white/5 px-4 py-2.5 text-xs font-medium text-slate-200 hover:bg-white/10 cursor-pointer"
                >
                  <span>Street + Sidewalk</span>
                </button>
                <button
                  onClick={() => void handleOpenRecordedArchive(0)}
                  disabled={archiveLoading}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/12 bg-white/5 px-4 py-2.5 text-xs font-medium text-slate-200 hover:bg-white/10 cursor-pointer disabled:opacity-60"
                >
                  <Clock className="h-3.5 w-3.5 text-amber-400" />
                  <span>{archiveLoading ? 'Loading…' : 'Roundabout 2h+'}</span>
                </button>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                {SAMPLE_SCENES.map((s) => (
                  <button
                    key={s.id}
                    onClick={() => handleSelectScene(s)}
                    className="rounded-md border border-white/12 bg-white/5 px-3 py-1.5 text-xs text-slate-300 hover:text-white hover:bg-white/10 cursor-pointer"
                  >
                    {s.label}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="relative w-full flex flex-col items-center justify-center overflow-hidden">
              <div
                onClick={handleMediaClick}
                className={`relative inline-block max-w-full max-h-[520px] ${placePoleMode ? 'cursor-crosshair' : ''}`}
              >
                {mediaKind === 'image' ? (
                  <img
                    ref={imgRef}
                    src={mediaUrl}
                    alt="Active detection frame"
                    onLoad={(e) => {
                      const img = e.currentTarget;
                      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                        setFrameAspect(img.naturalWidth / img.naturalHeight);
                      }
                      if (modelStatus === 'ready') void runOnceOnImage();
                    }}
                    className="block max-h-[520px] max-w-full w-auto h-auto object-contain select-none"
                    draggable={false}
                  />
                ) : (
                  <video
                    ref={videoRef}
                    src={mediaKind === 'video' ? mediaUrl : undefined}
                    crossOrigin={mediaKind === 'video' && mediaUrl && !mediaUrl.startsWith('blob:') ? 'anonymous' : undefined}
                    loop={mediaKind === 'video' && activeSceneId !== 'cctv-archive'}
                    preload="auto"
                    muted
                    playsInline
                    autoPlay
                    onEnded={() => {
                      if (activeSceneId === 'cctv-archive' && archiveClips.length > 0) {
                        openArchiveClip(archiveClips, archiveIndex + 1);
                      }
                    }}
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth > 0 && v.videoHeight > 0) {
                        setFrameAspect(v.videoWidth / v.videoHeight);
                      }
                      setErrorMsg('');
                    }}
                    onError={() => {
                      if (activeSceneId === 'cctv-archive') {
                        setErrorMsg('Could not load this CCTV clip right now. Try jumping to another minute.');
                      } else if (mediaKind === 'video') {
                        setErrorMsg('Could not play this video in your browser.');
                      }
                    }}
                    className="block max-h-[520px] max-w-full w-auto h-auto object-contain select-none"
                  />
                )}

                {/* Perspective-foreshortened elliptical ground light pools + lamp masts + forward prediction rays */}
                <svg
                  viewBox={`0 0 ${mapW} ${mapH}`}
                  preserveAspectRatio="none"
                  className="pointer-events-none absolute inset-0 h-full w-full overflow-hidden"
                >
                  <defs>
                    {uiPoles.map((p) => (
                      <radialGradient key={`vgrad-${p.id}`} id={`vgrad-${p.id}`} cx="50%" cy="50%" r="50%">
                        <stop offset="0%" stopColor="#fde68a" stopOpacity={(p.dim * 0.62).toFixed(2)} />
                        <stop offset="45%" stopColor="#fbbf24" stopOpacity={(p.dim * 0.28).toFixed(2)} />
                        <stop offset="100%" stopColor="#f59e0b" stopOpacity="0" />
                      </radialGradient>
                    ))}
                  </defs>

                  {uiPoles.map((p) => {
                    const { rx, ry, depth } = getPoleEllipse(p.y, poleRadius, frameAspect);
                    const px = p.x * mapW;
                    const py = p.y * mapH;
                    const erx = rx * mapW;
                    const ery = ry * mapH;
                    const lit = p.dim > 0.16;
                    const mastH = (3.4 + depth * 4.2);
                    return (
                      <g key={p.id}>
                        <ellipse
                          cx={px}
                          cy={py}
                          rx={erx}
                          ry={ery}
                          fill={`url(#vgrad-${p.id})`}
                          stroke={lit ? `rgba(251,191,36,${(0.22 + p.dim * 0.35).toFixed(2)})` : placePoleMode ? 'rgba(148,163,184,0.45)' : 'rgba(148,163,184,0.16)'}
                          strokeWidth={lit ? '0.28' : '0.22'}
                          strokeDasharray={lit ? undefined : '1.4 1.2'}
                        />
                        <line
                          x1={px}
                          y1={py}
                          x2={px}
                          y2={Math.max(1.5, py - mastH)}
                          stroke={lit ? 'rgba(253,230,138,0.85)' : 'rgba(148,163,184,0.5)'}
                          strokeWidth="0.34"
                        />
                        <circle
                          cx={px}
                          cy={Math.max(1.5, py - mastH)}
                          r={lit ? 0.9 + p.dim * 0.45 : 0.65}
                          fill={lit ? '#fef08a' : '#475569'}
                          stroke="#080b10"
                          strokeWidth="0.25"
                        />
                        <circle cx={px} cy={py} r="0.55" fill={lit ? '#fbbf24' : '#64748b'} />
                        <text
                          x={px}
                          y={py + Math.min(3.1, ery * 0.6 + 2.2)}
                          textAnchor="middle"
                          fill={lit ? '#fef3c7' : '#cbd5e1'}
                          fontSize="2.1"
                          fontFamily="IBM Plex Mono, monospace"
                          fontWeight="600"
                          style={{ paintOrder: 'stroke', stroke: '#080b10', strokeWidth: '0.65px' }}
                        >
                          {p.id} {Math.round(p.dim * 100)}%
                        </text>
                      </g>
                    );
                  })}

                  {uiTracks.map((tr) => {
                    if (tr.isParked || tr.speed < MOVE_THRESHOLD) return null;
                    const ray = getForwardRay(tr);
                    const col = CLASS_DISPLAY[tr.label]?.color ?? '#fbbf24';
                    return (
                      <line
                        key={`vray-${tr.id}`}
                        x1={tr.x * mapW}
                        y1={tr.y * mapH}
                        x2={ray.px * mapW}
                        y2={ray.py * mapH}
                        stroke={col}
                        strokeOpacity="0.68"
                        strokeWidth="0.45"
                        strokeDasharray="1.8 1.2"
                      />
                    );
                  })}
                </svg>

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
                          {tr.isParked ? 'PARKED' : `${Math.round(tr.confidence * 100)}%`}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {placePoleMode && (
                <div className="pointer-events-none absolute top-3 left-1/2 -translate-x-1/2 bg-[#080b10]/90 border border-amber-400/50 px-3 py-1 rounded text-xs text-amber-200">
                  Click anywhere on the street to drop a lamp pole
                </div>
              )}

              {activeSceneId === 'cctv-archive' && archiveClips.length > 0 && (
                <>
                  <video
                    key={archiveClips[(archiveIndex + 1) % archiveClips.length]?.url}
                    src={archiveClips[(archiveIndex + 1) % archiveClips.length]?.url}
                    crossOrigin="anonymous"
                    preload="auto"
                    muted
                    playsInline
                    className="hidden"
                  />
                  <div className="w-full flex items-center gap-2 border-t border-white/8 bg-[#0b1017] px-4 py-2 text-xs">
                    <button
                      onClick={() => openArchiveClip(archiveClips, archiveIndex - 1)}
                      className="p-1 rounded border border-white/10 text-slate-300 hover:text-white hover:bg-white/10 cursor-pointer"
                      aria-label="Previous minute"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" />
                    </button>
                    <span className="font-mono tabular-nums text-amber-300 whitespace-nowrap">
                      {archiveClips[archiveIndex]?.label ?? '06:00'}
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={archiveClips.length - 1}
                      value={archiveIndex}
                      onChange={(e) => openArchiveClip(archiveClips, Number(e.target.value))}
                      className="flex-1 accent-amber-500 cursor-pointer"
                      aria-label="Jump to minute in recorded CCTV archive"
                    />
                    <span className="font-mono tabular-nums text-slate-400 whitespace-nowrap">
                      {archiveClips[archiveClips.length - 1]?.label ?? '08:14'}
                    </span>
                    <button
                      onClick={() => openArchiveClip(archiveClips, archiveIndex + 1)}
                      className="p-1 rounded border border-white/10 text-slate-300 hover:text-white hover:bg-white/10 cursor-pointer"
                      aria-label="Next minute"
                    >
                      <ChevronRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </>
              )}
            </div>
          )}
        </div>

        <aside className="lg:col-span-4 bg-[#0b1017] p-4 flex flex-col justify-between gap-4">
          <div>
            <div className="flex items-center justify-between gap-2 mb-3">
              <div>
                <h3 className="text-sm font-semibold text-white">Live Lamp Map</h3>
                <p className="text-[11px] text-slate-400">1:1 synced to camera view</p>
              </div>
              <div className="flex items-center gap-1">
                <button
                  onClick={handleResetPoles}
                  className="p-1.5 rounded border border-white/10 text-slate-400 hover:text-white hover:bg-white/5 cursor-pointer"
                  title="Reset poles for this camera"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={handleClearPoles}
                  className="p-1.5 rounded border border-white/10 text-slate-400 hover:text-red-300 hover:bg-white/5 cursor-pointer"
                  title="Clear poles"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>

            <svg
              viewBox={`0 0 ${mapW} ${mapH}`}
              className="w-full h-auto rounded-lg border border-white/10 bg-[#070a0f] block"
            >
              <defs>
                {uiPoles.map((p) => (
                  <radialGradient key={`mgrad-${p.id}`} id={`mgrad-${p.id}`} cx="50%" cy="50%" r="50%">
                    <stop offset="0%" stopColor="#fde68a" stopOpacity={(0.12 + p.dim * 0.56).toFixed(2)} />
                    <stop offset="52%" stopColor="#fbbf24" stopOpacity={(p.dim * 0.26).toFixed(2)} />
                    <stop offset="100%" stopColor="#f59e0b" stopOpacity="0" />
                  </radialGradient>
                ))}
                <marker id="ray-arrow" viewBox="0 0 6 6" refX="4.5" refY="3" markerWidth="3.6" markerHeight="3.6" orient="auto-start-reverse">
                  <path d="M 0 0.8 L 5.2 3 L 0 5.2 z" fill="#fde68a" />
                </marker>
              </defs>

              {/* Subtle perspective ground grid (denser near horizon, wider toward camera) */}
              {[0.25, 0.4, 0.58, 0.78].map((gy) => (
                <line key={gy} x1={0} y1={gy * mapH} x2={mapW} y2={gy * mapH} stroke="rgba(255,255,255,0.05)" strokeWidth="0.3" />
              ))}
              {[0.15, 0.35, 0.5, 0.65, 0.85].map((gx) => (
                <line
                  key={gx}
                  x1={50 + (gx - 0.5) * 42}
                  y1={0}
                  x2={gx * mapW}
                  y2={mapH}
                  stroke="rgba(255,255,255,0.04)"
                  strokeWidth="0.28"
                />
              ))}

              {uiPoles.map((p) => {
                const { rx, ry } = getPoleEllipse(p.y, poleRadius, frameAspect);
                const px = p.x * mapW;
                const py = p.y * mapH;
                const erx = rx * mapW;
                const ery = ry * mapH;
                const lit = p.dim > 0.16;
                const anchor = p.x < 0.16 ? 'start' : p.x > 0.84 ? 'end' : 'middle';
                const labelY = p.y < 0.16 ? py + ery + 3.8 : py - ery - 1.6;
                return (
                  <g key={p.id}>
                    <ellipse
                      cx={px}
                      cy={py}
                      rx={erx}
                      ry={ery}
                      fill={lit ? `url(#mgrad-${p.id})` : 'rgba(51,65,85,0.1)'}
                      stroke={lit ? `rgba(251,191,36,${(0.32 + p.dim * 0.45).toFixed(2)})` : 'rgba(100,116,139,0.34)'}
                      strokeWidth="0.42"
                      strokeDasharray={lit ? undefined : '1.6 1.3'}
                    />
                    <circle cx={px} cy={py} r={lit ? 1.5 : 1.15} fill={lit ? '#fde047' : '#475569'} />
                    <text
                      x={px}
                      y={labelY}
                      textAnchor={anchor}
                      fill={lit ? '#fef3c7' : '#cbd5e1'}
                      fontSize="2.75"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      {p.id} · {Math.round(p.dim * 100)}%
                    </text>
                  </g>
                );
              })}

              {uiTracks.map((tr) => {
                const tx = tr.x * mapW;
                const ty = tr.y * mapH;
                const col = tr.isParked ? '#64748b' : CLASS_DISPLAY[tr.label]?.color ?? '#fbbf24';
                const ray = getForwardRay(tr);
                const rxEnd = ray.px * mapW;
                const ryEnd = ray.py * mapH;
                const hasRay = !tr.isParked && tr.speed >= MOVE_THRESHOLD && Math.hypot(rxEnd - tx, ryEnd - ty) > 2;
                const anchor = tr.x > 0.72 ? 'end' : 'start';
                const labelX = tr.x > 0.72 ? tx - 2.4 : tx + 2.4;
                return (
                  <g key={tr.id}>
                    {hasRay && (
                      <>
                        <line
                          x1={tx}
                          y1={ty}
                          x2={rxEnd}
                          y2={ryEnd}
                          stroke={col}
                          strokeOpacity="0.28"
                          strokeWidth={isFastVehicle(tr.label) ? 2.6 : 1.5}
                          strokeLinecap="round"
                        />
                        <line
                          x1={tx}
                          y1={ty}
                          x2={rxEnd}
                          y2={ryEnd}
                          stroke={col}
                          strokeWidth="0.7"
                          strokeDasharray="1.8 1.2"
                          markerEnd="url(#ray-arrow)"
                        />
                      </>
                    )}
                    <circle cx={tx} cy={ty} r={tr.label === 'person' ? 1.4 : 1.7} fill={col} stroke="#070a0f" strokeWidth="0.35" />
                    <text
                      x={labelX}
                      y={ty + 0.9}
                      textAnchor={anchor}
                      fill={col}
                      fontSize="2.55"
                      fontFamily="IBM Plex Mono, monospace"
                    >
                      #{tr.id} {tr.isParked ? 'park' : tr.label === 'person' ? 'ped' : tr.label.slice(0, 3)}
                    </text>
                  </g>
                );
              })}

              {uiPoles.length === 0 && (
                <text x={mapW / 2} y={mapH / 2} textAnchor="middle" fill="#64748b" fontSize="3.4">
                  Enable &quot;Place Poles&quot; &amp; click video
                </text>
              )}
            </svg>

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
                      <div className="h-full rounded bg-amber-400 transition-all duration-100" style={{ width: `${pct}%` }} />
                    </div>
                    <div className="mt-1 text-[11px] text-slate-400 truncate">{p.reason}</div>
                  </div>
                );
              })}
            </div>
          </div>

          <p className="text-[11px] text-slate-400 leading-relaxed border-t border-white/8 pt-3">
            Fast vehicles project <strong className="text-amber-300">2.2s ahead</strong> to pre-light poles before arrival. Pedestrians project <strong className="text-emerald-300">0.55s</strong> and stay lit. Parked cars dim off after{' '}
            <span className="font-mono text-slate-200">{parkedTimeout}s</span>.
          </p>
        </aside>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/8 bg-[#111722] px-5 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-slate-400">
          <span className={modelStatus === 'ready' ? 'text-emerald-300 font-medium' : 'text-slate-300'}>
            {modelStatus === 'loading' ? 'Loading model…' : modelStatus === 'ready' ? 'Ready (worker)' : 'Unavailable'}
          </span>
          <span className="text-white/20" aria-hidden="true">·</span>
          <div className="inline-flex items-center gap-1">
            {BUILTIN_MODELS.map((m) => (
              <button
                key={m.id}
                onClick={() => setSelectedModelId(m.id)}
                className={`px-2 py-0.5 rounded text-[11px] border transition-colors cursor-pointer whitespace-nowrap ${
                  selectedModelId === m.id
                    ? 'bg-amber-500/20 border-amber-400/50 text-amber-200 font-medium'
                    : 'border-white/10 text-slate-400 hover:text-white hover:bg-white/5'
                }`}
                title={m.note}
              >
                {m.shortLabel}
              </button>
            ))}
          </div>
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
          <span>{uiTracks.filter((t) => t.isParked).length} parked</span>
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
