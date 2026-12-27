import React, { useMemo, useState } from 'react';
import { Download, Plus, Trash2 } from 'lucide-react';

interface CameraItem {
  id: string;
  source: string;
  calibration: string;
}

interface PoleItem {
  id: string;
  x: number;
  y: number;
  radius: number;
}

function downloadText(filename: string, content: string) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

const WORLD_W = 36;
const WORLD_H = 16;

export const ConfigBuilder: React.FC = () => {
  const [modelFile, setModelFile] = useState('rfdetr-coco.onnx');
  const [labelsFile, setLabelsFile] = useState('labels_coco.json');
  const [conf, setConf] = useState(0.5);
  const [every, setEvery] = useState(2);
  const [floorPct, setFloorPct] = useState(18);
  const [holdSec, setHoldSec] = useState(3.0);

  const [cameras, setCameras] = useState<CameraItem[]>([
    { id: 'CAM-01', source: 'chel.mp4', calibration: 'cam1_cal.json' },
    { id: 'CAM-02', source: 'cam2.mp4', calibration: 'cam2_cal.json' },
  ]);

  const [poles, setPoles] = useState<PoleItem[]>([
    { id: 'POLE-1', x: 5, y: 8, radius: 6.5 },
    { id: 'POLE-2', x: 14, y: 8, radius: 6.5 },
    { id: 'POLE-3', x: 23, y: 8, radius: 6.5 },
    { id: 'POLE-4', x: 31, y: 8, radius: 6.5 },
  ]);

  const [selectedPole, setSelectedPole] = useState<string | null>(null);
  const [poleRadius, setPoleRadius] = useState(6.5);

  const jsonConfig = useMemo(() => {
    return JSON.stringify(
      {
        model: modelFile.trim() || 'rfdetr-coco.onnx',
        labels: labelsFile.trim() || 'labels_coco.json',
        cameras: cameras.map((c) => ({
          id: c.id,
          source: c.source,
          calibration: c.calibration || null,
        })),
        light_zones: poles.map((p) => ({
          id: p.id,
          x: Number(p.x.toFixed(1)),
          y: Number(p.y.toFixed(1)),
          radius: p.radius,
        })),
        lighting_rules: {
          base_floor_dim: Number((floorPct / 100).toFixed(2)),
          hold_time_sec: holdSec,
          ramp_up_per_sec: 0.65,
          ramp_down_per_sec: 0.22,
          watchdog_timeout_sec: 2.0,
          confidence_threshold: Number(conf.toFixed(2)),
          detect_every_n_frames: every,
        },
      },
      null,
      2
    );
  }, [modelFile, labelsFile, cameras, poles, floorPct, holdSec, conf, every]);

  const handleMapClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if ((e.target as Element).getAttribute('data-pole')) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * WORLD_W;
    const y = ((e.clientY - rect.top) / rect.height) * WORLD_H;
    const nextIdx = poles.length + 1;
    const newId = `POLE-${nextIdx}`;
    setPoles((prev) => [...prev, { id: newId, x: Math.max(1, Math.min(WORLD_W - 1, x)), y: Math.max(1, Math.min(WORLD_H - 1, y)), radius: poleRadius }]);
    setSelectedPole(newId);
  };

  const handleAddCamera = () => {
    const n = cameras.length + 1;
    setCameras((prev) => [
      ...prev,
      { id: `CAM-0${n}`, source: `cam${n}.mp4`, calibration: `cam${n}_cal.json` },
    ]);
  };

  const handleRemoveCamera = (idx: number) => {
    setCameras((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleUpdateCamera = (idx: number, patch: Partial<CameraItem>) => {
    setCameras((prev) => prev.map((c, i) => (i === idx ? { ...c, ...patch } : c)));
  };

  const handleRemoveSelectedPole = () => {
    if (!selectedPole) return;
    setPoles((prev) => prev.filter((p) => p.id !== selectedPole));
    setSelectedPole(null);
  };

  return (
    <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Visual Pole Map + Camera Inputs */}
      <div className="lg:col-span-7 flex flex-col gap-6">
        <div className="rounded-xl border border-white/10 bg-[#0f151f] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-white">Interactive Street Pole Map</h3>
              <p className="text-xs text-slate-400">Click anywhere along the road to add a streetlight pole (in meters).</p>
            </div>
            {selectedPole && (
              <button
                onClick={handleRemoveSelectedPole}
                className="inline-flex items-center gap-1.5 rounded-md border border-red-400/30 bg-red-500/10 px-2.5 py-1.5 text-xs text-red-300 hover:bg-red-500/20 cursor-pointer whitespace-nowrap shrink-0"
              >
                <Trash2 className="h-3.5 w-3.5" />
                <span>Remove {selectedPole}</span>
              </button>
            )}
          </div>

          <svg
            viewBox={`0 0 ${WORLD_W} ${WORLD_H}`}
            onClick={handleMapClick}
            className="w-full h-auto rounded-lg border border-white/10 bg-[#080c12] cursor-crosshair block"
          >
            {/* Subtle roadway */}
            <rect x="0" y="3.5" width={WORLD_W} height="9" fill="#121923" />
            <line x1="0" y1="8" x2={WORLD_W} y2="8" stroke="rgba(245,190,68,0.35)" strokeWidth="0.16" strokeDasharray="1.2 1.2" />
            {Array.from({ length: 7 }).map((_, i) => {
              const mx = i * 6;
              return (
                <text key={mx} x={mx + 0.4} y="15.2" fill="rgba(148,163,184,0.6)" fontSize="0.85" fontFamily="IBM Plex Mono, monospace">
                  {mx}m
                </text>
              );
            })}

            {poles.map((p) => {
              const active = p.id === selectedPole;
              return (
                <g
                  key={p.id}
                  data-pole="true"
                  onClick={(ev) => {
                    ev.stopPropagation();
                    setSelectedPole(p.id);
                  }}
                  className="cursor-pointer"
                >
                  <circle
                    data-pole="true"
                    cx={p.x}
                    cy={p.y}
                    r={p.radius}
                    fill={active ? 'rgba(245,158,11,0.2)' : 'rgba(245,158,11,0.1)'}
                    stroke={active ? '#fbbf24' : 'rgba(245,158,11,0.45)'}
                    strokeWidth={active ? '0.2' : '0.12'}
                  />
                  <circle data-pole="true" cx={p.x} cy={p.y} r="0.55" fill={active ? '#fbbf24' : '#f59e0b'} />
                  <text
                    data-pole="true"
                    x={p.x}
                    y={p.y - 0.9}
                    textAnchor="middle"
                    fill="#f8fafc"
                    fontSize="0.95"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {p.id}
                  </text>
                </g>
              );
            })}
          </svg>

          <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-4">
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">New Pole Radius</span>
              <input
                type="range"
                min={3}
                max={12}
                step={0.5}
                value={poleRadius}
                onChange={(e) => setPoleRadius(Number(e.target.value))}
                className="accent-amber-500 cursor-pointer"
              />
              <span className="font-mono tabular-nums text-slate-200">{poleRadius.toFixed(1)} m</span>
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Standby Floor</span>
              <input
                type="range"
                min={10}
                max={40}
                step={2}
                value={floorPct}
                onChange={(e) => setFloorPct(Number(e.target.value))}
                className="accent-amber-500 cursor-pointer"
              />
              <span className="font-mono tabular-nums text-slate-200">{floorPct}%</span>
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Hold After Exit</span>
              <input
                type="range"
                min={1}
                max={8}
                step={0.5}
                value={holdSec}
                onChange={(e) => setHoldSec(Number(e.target.value))}
                className="accent-amber-500 cursor-pointer"
              />
              <span className="font-mono tabular-nums text-slate-200">{holdSec.toFixed(1)} s</span>
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Confidence Cutoff</span>
              <input
                type="range"
                min={0.3}
                max={0.75}
                step={0.05}
                value={conf}
                onChange={(e) => setConf(Number(e.target.value))}
                className="accent-amber-500 cursor-pointer"
              />
              <span className="font-mono tabular-nums text-slate-200">{Math.round(conf * 100)}%</span>
            </label>
          </div>
        </div>

        {/* Camera Inputs */}
        <div className="rounded-xl border border-white/10 bg-[#0f151f] p-5">
          <div className="flex items-center justify-between gap-3 mb-4">
            <h3 className="text-sm font-semibold text-white">Cameras & Model Files</h3>
            <button
              onClick={handleAddCamera}
              className="inline-flex items-center gap-1.5 rounded-md border border-white/12 bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/10 cursor-pointer whitespace-nowrap shrink-0"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>Add Camera</span>
            </button>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mb-4">
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">ONNX Model</span>
              <input
                value={modelFile}
                onChange={(e) => setModelFile(e.target.value)}
                className="rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-amber-400"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Labels JSON</span>
              <input
                value={labelsFile}
                onChange={(e) => setLabelsFile(e.target.value)}
                className="rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-amber-400"
              />
            </label>
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-slate-400">Detect Every Nth Frame</span>
              <select
                value={every}
                onChange={(e) => setEvery(Number(e.target.value))}
                className="rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-amber-400 cursor-pointer"
              >
                <option value={1}>Every frame (1)</option>
                <option value={2}>Every 2nd frame (2 — Recommended)</option>
                <option value={3}>Every 3rd frame (3 — Fastest)</option>
              </select>
            </label>
          </div>

          <div className="flex flex-col gap-2.5">
            {cameras.map((cam, idx) => (
              <div key={idx} className="grid grid-cols-12 gap-2 items-center">
                <input
                  value={cam.id}
                  onChange={(e) => handleUpdateCamera(idx, { id: e.target.value })}
                  placeholder="CAM-01"
                  className="col-span-3 rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-amber-400"
                />
                <input
                  value={cam.source}
                  onChange={(e) => handleUpdateCamera(idx, { source: e.target.value })}
                  placeholder="video.mp4 or 0 or rtsp://..."
                  className="col-span-5 rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-white outline-none focus:border-amber-400"
                />
                <input
                  value={cam.calibration}
                  onChange={(e) => handleUpdateCamera(idx, { calibration: e.target.value })}
                  placeholder="cam1_cal.json"
                  className="col-span-3 rounded-md border border-white/12 bg-[#080c12] px-2.5 py-1.5 font-mono text-xs text-slate-300 outline-none focus:border-amber-400"
                />
                <button
                  onClick={() => handleRemoveCamera(idx)}
                  disabled={cameras.length <= 1}
                  className="col-span-1 flex items-center justify-center py-1.5 text-slate-400 hover:text-red-300 disabled:opacity-30 cursor-pointer"
                  aria-label="Remove camera"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Right: Live JSON Preview + One-Click Downloads */}
      <div className="lg:col-span-5 rounded-xl border border-white/10 bg-[#0d121a] overflow-hidden">
        <div className="border-b border-white/8 bg-[#111722] px-5 py-4 flex items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-white">Corridor JSON</h3>
            <p className="text-xs text-slate-400">Live configuration synced to the map and sliders.</p>
          </div>
          <button
            onClick={() => downloadText('cameras.json', jsonConfig)}
            className="inline-flex items-center gap-1.5 rounded-md bg-amber-500 px-3 py-2 text-xs font-semibold text-[#080b10] hover:bg-amber-400 cursor-pointer whitespace-nowrap shrink-0"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export JSON</span>
          </button>
        </div>
        <pre className="max-h-[420px] overflow-auto p-5 font-mono text-[12px] leading-relaxed text-slate-300">
          <code>{jsonConfig}</code>
        </pre>
      </div>
    </div>
  );
};
