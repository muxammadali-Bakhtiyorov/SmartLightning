import React from 'react';
import { ArrowRight } from 'lucide-react';
import { LIGHTING_PROFILES } from './data/lighting';
import { LiveModelTester } from './components/LiveModelTester';
import { ClipGallery } from './components/ClipGallery';
import { ConfigBuilder } from './components/ConfigBuilder';
import { EnergyCalculator } from './components/EnergyCalculator';

const HERO_IMG = '/src/assets/images/hero_smart_street_1798315854350.jpg';
const CORRIDOR_IMG = '/src/assets/images/cap_night_corridor_1798315855693.jpg';
const MULTICAM_IMG = '/src/assets/images/cap_multi_camera_1798315854281.jpg';
const HARDWARE_IMG = '/src/assets/images/cap_edge_hardware_1798315855078.jpg';

const STEPS = [
  {
    num: '01',
    title: 'Detect every road user',
    body: 'A single trained RF-DETR model detects people, bicycles, e-scooters, motorcycles, and cars with background-aware scoring and shape filtering so random signs or plates stay rejected.',
  },
  {
    num: '02',
    title: 'Link all camera angles',
    body: 'Four-corner ground calibration converts each camera view into shared street meters. Overlapping views within 1.8 meters merge into one Global ID that persists across handoffs.',
  },
  {
    num: '03',
    title: 'Measure speed and predict path',
    body: 'Smoothed ground velocity computes real-world speed in m/s and km/h, then projects each tracked object forward between 1.8 and 3.8 seconds along its travel path.',
  },
  {
    num: '04',
    title: 'Brighten ahead, dim behind',
    body: 'Poles pre-light before arrival, hold brightness for three seconds after passing, ramp smoothly to stop flicker, and fall back to 100% if cameras disconnect.',
  },
];

export default function App() {
  return (
    <div className="min-h-screen bg-[#080b10] text-[#eef2f6]">
      <header className="sticky top-0 z-40 h-16 border-b border-white/8 bg-[#080b10]/94 backdrop-blur-md">
        <div className="mx-auto flex h-full max-w-[1200px] items-center justify-between gap-8 px-6">
          <a
            href="#top"
            className="text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0"
          >
            LumenPath
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-400">
            <a href="#live-tester" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Live Tester
            </a>
            <a href="#how-it-works" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              How It Works
            </a>
            <a href="#energy" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Energy Impact
            </a>
            <a href="#config-builder" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Corridor Map
            </a>
          </nav>

          <a
            href="#live-tester"
            className="inline-flex items-center gap-2 rounded-md bg-amber-500 px-4 py-2 text-xs font-semibold text-[#080b10] transition-colors hover:bg-amber-400 whitespace-nowrap shrink-0"
          >
            <span>Test Model</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </a>
        </div>
      </header>

      <main id="top">
        <section className="relative overflow-hidden border-b border-white/8">
          <div className="relative min-h-[600px] lg:min-h-[660px] flex items-end">
            <img
              src={HERO_IMG}
              alt="Adaptive warm streetlights illuminating a wet city crosswalk with a pedestrian and approaching cyclist"
              referrerPolicy="no-referrer"
              className="absolute inset-0 h-full w-full object-cover object-center"
            />
            <div
              className="absolute inset-0 bg-gradient-to-t from-[#080b10] via-[#080b10]/68 to-[#080b10]/32"
              aria-hidden="true"
            />
            <div
              className="absolute inset-0 bg-gradient-to-r from-[#080b10]/92 via-[#080b10]/45 to-transparent"
              aria-hidden="true"
            />

            <div className="relative z-10 mx-auto w-full max-w-[1200px] px-6 pb-16 pt-28">
              <div className="max-w-2xl">
                <p className="text-sm font-medium text-amber-400 tracking-wide mb-4">
                  Multi-camera vision · Real-time ground tracking · Fail-safe dimming
                </p>
                <h1 className="text-[clamp(2.4rem,4.5vw,3.9rem)] font-bold leading-[1.08] tracking-tight text-white text-balance">
                  Street lighting that sees every angle and lights ahead.
                </h1>
                <p className="mt-5 max-w-xl text-base leading-relaxed text-slate-300">
                  LumenPath links ordinary street cameras into one shared map. It detects pedestrians, bicycles, scooters, motorcycles, and cars, calculates their real speed, predicts where they are headed, and smoothly brightens the poles in front of them.
                </p>
                <div className="mt-8 flex flex-wrap items-center gap-5">
                  <a
                    href="#live-tester"
                    className="inline-flex items-center gap-2 rounded-md bg-amber-500 px-5 py-3 text-sm font-semibold text-[#080b10] transition-colors hover:bg-amber-400 whitespace-nowrap shrink-0"
                  >
                    <span>Test Your Model Live</span>
                    <ArrowRight className="h-4 w-4" />
                  </a>
                  <a
                    href="#config-builder"
                    className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-200 hover:text-amber-300 transition-colors whitespace-nowrap shrink-0"
                  >
                    <span>Configure light poles</span>
                  </a>
                </div>
              </div>
            </div>
          </div>

          <div className="border-t border-white/8 bg-[#0b0f16]">
            <div className="mx-auto grid max-w-[1200px] grid-cols-2 md:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-white/8 px-6">
              <div className="py-5 pr-6">
                <div className="font-mono tabular-nums text-2xl font-semibold text-white">5 Classes</div>
                <div className="mt-1 text-xs text-slate-400">Person, bike, scooter, moto, car</div>
              </div>
              <div className="py-5 md:px-6">
                <div className="font-mono tabular-nums text-2xl font-semibold text-white">1.8 m</div>
                <div className="mt-1 text-xs text-slate-400">Cross-camera ground merge radius</div>
              </div>
              <div className="py-5 pr-6 md:px-6">
                <div className="font-mono tabular-nums text-2xl font-semibold text-white">1.8–3.8 s</div>
                <div className="mt-1 text-xs text-slate-400">Speed-aware path prediction lead</div>
              </div>
              <div className="py-5 md:pl-6">
                <div className="font-mono tabular-nums text-2xl font-semibold text-amber-400">100%</div>
                <div className="mt-1 text-xs text-slate-400">Watchdog fail-safe on camera loss</div>
              </div>
            </div>
          </div>
        </section>

        <section id="live-tester" className="mx-auto max-w-[1200px] px-6 py-24">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-amber-400 tracking-wide">Live Model Tester</p>
            <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
              Drop in your ONNX model and test real street footage right here.
            </h2>
            <p className="mt-3 text-sm leading-relaxed text-slate-400">
              Runs locally inside your browser using WebGPU or WebAssembly — no uploads, no servers. Test photos, videos, or a live webcam stream with optional low-light boosting and input scaling controls.
            </p>
          </div>
          <LiveModelTester />
        </section>

        <section className="border-t border-white/8 bg-[#0b0f16] py-24">
          <div className="mx-auto max-w-[1200px] px-6">
            <div className="max-w-2xl">
              <p className="text-xs font-medium text-amber-400 tracking-wide">How Tracking Connects to Light</p>
              <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
                Compare raw night scenes with tracked speed and path vectors.
              </h2>
            </div>
            <ClipGallery />
          </div>
        </section>

        <section id="how-it-works" className="mx-auto max-w-[1200px] px-6 py-24">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-amber-400 tracking-wide">How It Works</p>
            <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
              From raw camera footage to smooth adaptive light in four steps.
            </h2>
          </div>

          <div className="mt-12 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-x-8 gap-y-10 border-t border-white/10 pt-10">
            {STEPS.map((s) => (
              <div key={s.num} className="flex flex-col">
                <span className="font-mono tabular-nums text-sm font-medium text-amber-400">
                  {s.num}.
                </span>
                <h3 className="mt-2 text-lg font-semibold text-white">{s.title}</h3>
                <p className="mt-2.5 text-sm leading-relaxed text-slate-400">{s.body}</p>
              </div>
            ))}
          </div>

          <div className="mt-12 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
            <article className="lg:col-span-7 flex flex-col overflow-hidden rounded-xl border border-white/10 bg-[#0f151f]">
              <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#0a0e14]">
                <img
                  src={MULTICAM_IMG}
                  alt="Elevated street-pole camera angle covering crosswalks, bicycle lane, pedestrians, and an approaching car at night"
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-cover"
                />
              </div>
              <div className="p-7">
                <p className="text-xs font-medium text-slate-400">Homography calibration · Global ID handoff</p>
                <h3 className="mt-2 text-xl font-semibold text-white">
                  Connect every camera angle into one street map.
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                  Calibrate each camera once by clicking four road corners. Foot-points convert into shared meters so overlapping cameras merge duplicates and pass the same Global ID cleanly from pole to pole.
                </p>
              </div>
            </article>

            <article className="lg:col-span-5 flex flex-col overflow-hidden rounded-xl border border-white/10 bg-[#0f151f]">
              <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#0a0e14]">
                <img
                  src={HARDWARE_IMG}
                  alt="Matte charcoal smart LED streetlamp fixture with compact wireless control node"
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-cover"
                />
              </div>
              <div className="p-7">
                <p className="text-xs font-medium text-slate-400">Anti-flicker ramping · Hardware hook</p>
                <h3 className="mt-2 text-xl font-semibold text-white">Ready for real LED dimmers.</h3>
                <p className="mt-2.5 text-sm leading-relaxed text-slate-400">
                  Smooth ramp-up (+65%/s) and ramp-down (-22%/s) plug straight into DALI-2, DMX, MQTT, or an ESP32 relay. Two seconds without frames automatically forces all lamps to 100%.
                </p>
              </div>
            </article>
          </div>
        </section>

        <section id="energy" className="border-t border-white/8 bg-[#0b0f16] py-24">
          <div className="mx-auto max-w-[1200px] px-6">
            <div className="max-w-2xl">
              <p className="text-xs font-medium text-amber-400 tracking-wide">Energy &amp; Carbon Impact</p>
              <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
                Estimate annual electricity and CO₂ savings for any street.
              </h2>
            </div>
            <EnergyCalculator />
          </div>
        </section>

        <section id="lighting-rules" className="mx-auto max-w-[1200px] px-6 py-24">
          <div className="max-w-2xl">
            <p className="text-xs font-medium text-amber-400 tracking-wide">Lighting Rules</p>
            <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
              Faster road users trigger brighter light further down the street.
            </h2>
          </div>

          <div className="mt-10 overflow-x-auto border-t border-white/10">
            <table className="w-full min-w-[640px] text-left border-collapse">
              <thead>
                <tr className="border-b border-white/10 text-xs font-medium text-slate-400">
                  <th className="py-3.5 pr-4">Road User</th>
                  <th className="py-3.5 px-4">Target Brightness</th>
                  <th className="py-3.5 px-4">Look-Ahead Lead</th>
                  <th className="py-3.5 px-4">Post-Exit Hold</th>
                  <th className="py-3.5 pl-4">Behavior</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/8 text-sm">
                {LIGHTING_PROFILES.map((row) => (
                  <tr key={row.user} className="hover:bg-white/[0.02] transition-colors">
                    <td className="py-4 pr-4 font-medium text-white">{row.user}</td>
                    <td className="py-4 px-4 font-mono tabular-nums text-amber-400">{row.target}</td>
                    <td className="py-4 px-4 font-mono tabular-nums text-slate-200">{row.lead}</td>
                    <td className="py-4 px-4 font-mono tabular-nums text-slate-300">{row.hold}</td>
                    <td className="py-4 pl-4 text-slate-400">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <figure className="mt-14 overflow-hidden rounded-xl border border-white/10 bg-[#0d121a]">
            <div className="relative aspect-[16/9] w-full overflow-hidden">
              <img
                src={CORRIDOR_IMG}
                alt="Urban night boulevard where smart streetlights glow brightest over an active crosswalk and dim smoothly along empty road sections"
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />
            </div>
            <figcaption className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 px-6 py-4 text-xs text-slate-400 border-t border-white/8">
              <span>Adaptive lighting wave along an urban corridor</span>
              <span className="font-mono tabular-nums text-slate-300">
                18% standby floor · 78–96% active target · 3.0 s hold fade
              </span>
            </figcaption>
          </figure>
        </section>

        <section id="config-builder" className="border-t border-white/8 bg-[#0b0f16] py-24">
          <div className="mx-auto max-w-[1200px] px-6">
            <div className="max-w-2xl">
              <p className="text-xs font-medium text-amber-400 tracking-wide">Corridor Map</p>
              <h2 className="mt-2 text-3xl sm:text-4xl font-bold tracking-tight text-white text-balance">
                Place streetlight poles and configure camera zones.
              </h2>
              <p className="mt-3 text-sm leading-relaxed text-slate-400">
                Click the street grid to add poles, tune dimming thresholds, and export your corridor layout as JSON.
              </p>
            </div>
            <ConfigBuilder />
          </div>
        </section>
      </main>

      <footer className="border-t border-white/8 bg-[#080b10] py-12">
        <div className="mx-auto flex max-w-[1200px] flex-col sm:flex-row items-start sm:items-center justify-between gap-6 px-6 text-xs text-slate-400">
          <div className="flex flex-col sm:flex-row sm:items-center gap-2 sm:gap-4">
            <span className="text-sm font-bold tracking-tight text-white">LumenPath</span>
            <span className="hidden sm:inline text-white/20" aria-hidden="true">·</span>
            <span>Autonomous multi-camera night street lighting system</span>
          </div>
          <div className="flex flex-wrap items-center gap-6">
            <a href="#live-tester" className="hover:text-white transition-colors whitespace-nowrap">
              Live Tester
            </a>
            <a href="#how-it-works" className="hover:text-white transition-colors whitespace-nowrap">
              How It Works
            </a>
            <a href="#energy" className="hover:text-white transition-colors whitespace-nowrap">
              Energy Impact
            </a>
            <a href="#config-builder" className="hover:text-white transition-colors whitespace-nowrap">
              Corridor Map
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
