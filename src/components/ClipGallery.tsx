import React, { useState } from 'react';

const CROSSWALK_IMG = '/src/assets/images/gallery_crosswalk_night_1798377042395.jpg';
const AVENUE_IMG = '/src/assets/images/gallery_avenue_traffic_1798377041939.jpg';

interface DiagramBox {
  id: string;
  label: string;
  color: string;
  x: number;
  y: number;
  w: number;
  h: number;
  speed: string;
  pathTo: [number, number];
}

const SCENES: {
  id: string;
  title: string;
  subtitle: string;
  img: string;
  alt: string;
  lightReadout: string;
  boxes: DiagramBox[];
}[] = [
  {
    id: 'crosswalk',
    title: 'Crosswalk & Bike Lane',
    subtitle: 'Pedestrians and cyclist tracked together with separate lead horizons',
    img: CROSSWALK_IMG,
    alt: 'Elevated wet night crosswalk showing two pedestrians with umbrellas and a cyclist approaching on the right',
    lightReadout: 'Pole N2: 88% (pre-lit for cyclist)',
    boxes: [
      { id: '#12', label: 'Person', color: '#38bdf8', x: 27, y: 49, w: 8, h: 33, speed: '4.7 km/h', pathTo: [42, 76] },
      { id: '#13', label: 'Person', color: '#38bdf8', x: 36, y: 46, w: 8.5, h: 34, speed: '5.1 km/h', pathTo: [50, 74] },
      { id: '#14', label: 'Bicycle', color: '#34d399', x: 75, y: 50, w: 17, h: 31, speed: '16.4 km/h', pathTo: [58, 69] },
    ],
  },
  {
    id: 'avenue',
    title: 'Two-Lane Night Avenue',
    subtitle: 'Motorized vehicles trigger longer look-ahead illumination down the road',
    img: AVENUE_IMG,
    alt: 'High-angle night view of a two-lane street with two passenger cars and a motorcyclist ahead',
    lightReadout: 'Pole S3: 96% (3.8 s vehicle lead)',
    boxes: [
      { id: '#21', label: 'Car', color: '#fbbf24', x: 42, y: 57, w: 10, h: 17, speed: '34.2 km/h', pathTo: [53, 87] },
      { id: '#22', label: 'Car', color: '#fbbf24', x: 62, y: 63, w: 19, h: 24, speed: '29.8 km/h', pathTo: [57, 51] },
      { id: '#23', label: 'Moto', color: '#fb923c', x: 49, y: 43, w: 3.4, h: 9.5, speed: '38.5 km/h', pathTo: [47, 31] },
    ],
  },
];

export const ClipGallery: React.FC = () => {
  const [showOverlays, setShowOverlays] = useState(true);

  return (
    <div className="mt-10">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-5">
        <p className="text-xs text-slate-400">
          Illustrative pipeline diagrams showing how bounding boxes, foot-points, and predicted paths map to pole brightness.
        </p>
        <div className="flex items-center gap-1 p-1 rounded-lg bg-[#080c12] border border-white/10">
          <button
            onClick={() => setShowOverlays(true)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              showOverlays ? 'bg-amber-500/20 text-amber-200 border border-amber-400/40' : 'text-slate-400 border border-transparent hover:text-white'
            }`}
          >
            Tracked Overlay
          </button>
          <button
            onClick={() => setShowOverlays(false)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
              !showOverlays ? 'bg-white/12 text-white' : 'text-slate-400 border border-transparent hover:text-white'
            }`}
          >
            Raw Night Feed
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {SCENES.map((scene) => (
          <figure key={scene.id} className="overflow-hidden rounded-xl border border-white/10 bg-[#0f151f]">
            <div className="relative aspect-[16/9] w-full overflow-hidden bg-[#080b10]">
              <img
                src={scene.img}
                alt={scene.alt}
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />

              {showOverlays && (
                <>
                  <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
                    {scene.boxes.map((b) => {
                      const fx = b.x + b.w * 0.5;
                      const fy = b.y + b.h;
                      return (
                        <g key={b.id}>
                          <line
                            x1={fx}
                            y1={fy}
                            x2={b.pathTo[0]}
                            y2={b.pathTo[1]}
                            stroke={b.color}
                            strokeWidth="0.6"
                            strokeDasharray="1.8 1.2"
                          />
                          <circle cx={fx} cy={fy} r="1.1" fill={b.color} />
                          <circle cx={b.pathTo[0]} cy={b.pathTo[1]} r="0.9" fill={b.color} opacity="0.85" />
                        </g>
                      );
                    })}
                  </svg>

                  <div className="pointer-events-none absolute inset-0">
                    {scene.boxes.map((b) => (
                      <div
                        key={b.id}
                        className="absolute border-2"
                        style={{
                          left: `${b.x}%`,
                          top: `${b.y}%`,
                          width: `${b.w}%`,
                          height: `${b.h}%`,
                          borderColor: b.color,
                        }}
                      >
                        <div
                          className="absolute -top-5 left-0 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-[#080b10] whitespace-nowrap leading-none"
                          style={{ backgroundColor: b.color }}
                        >
                          {b.id} {b.label} · {b.speed}
                        </div>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>

            <figcaption className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 px-5 py-4 border-t border-white/8 text-xs">
              <div>
                <div className="font-semibold text-white">{scene.title}</div>
                <div className="mt-0.5 text-slate-400">{scene.subtitle}</div>
              </div>
              <span className="font-mono tabular-nums text-amber-300 shrink-0">{scene.lightReadout}</span>
            </figcaption>
          </figure>
        ))}
      </div>
    </div>
  );
};
