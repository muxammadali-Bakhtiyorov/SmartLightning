import React, { useMemo, useState } from 'react';

type TrafficProfile = 'park' | 'neighborhood' | 'avenue';

const HOURS = ['18:00', '19:00', '20:00', '21:00', '22:00', '23:00', '00:00', '01:00', '02:00', '03:00', '04:00', '05:00'];

// Typical hourly occupancy factor (0..1) representing fraction of time poles are active vs 18% standby floor
const OCCUPANCY_CURVES: Record<TrafficProfile, { label: string; curve: number[] }> = {
  park: {
    label: 'Quiet Park',
    curve: [0.42, 0.36, 0.25, 0.16, 0.08, 0.04, 0.02, 0.02, 0.02, 0.03, 0.05, 0.12],
  },
  neighborhood: {
    label: 'Neighborhood',
    curve: [0.68, 0.60, 0.48, 0.36, 0.24, 0.15, 0.09, 0.06, 0.06, 0.07, 0.12, 0.28],
  },
  avenue: {
    label: 'Busy Avenue',
    curve: [0.85, 0.78, 0.68, 0.56, 0.42, 0.30, 0.22, 0.16, 0.14, 0.16, 0.26, 0.48],
  },
};

export const EnergyCalculator: React.FC = () => {
  const [poles, setPoles] = useState(120);
  const [watts, setWatts] = useState(120);
  const [hoursPerNight, setHoursPerNight] = useState(10);
  const [ratePerKwh, setRatePerKwh] = useState(0.14);
  const [profile, setProfile] = useState<TrafficProfile>('neighborhood');

  const stats = useMemo(() => {
    const curve = OCCUPANCY_CURVES[profile].curve;
    const baseFloor = 0.18;
    const activeAvg = 0.88;
    const hourlyAdaptivePct = curve.map((occ) => (baseFloor + (activeAvg - baseFloor) * occ) * 100);
    const avgAdaptiveRatio = hourlyAdaptivePct.reduce((s, v) => s + v, 0) / hourlyAdaptivePct.length / 100;
    const savedPct = (1 - avgAdaptiveRatio) * 100;

    const alwaysOnKwhYr = (poles * watts * hoursPerNight * 365) / 1000;
    const adaptiveKwhYr = alwaysOnKwhYr * avgAdaptiveRatio;
    const savedKwhYr = alwaysOnKwhYr - adaptiveKwhYr;
    const savedUsdYr = savedKwhYr * ratePerKwh;
    const savedCo2KgYr = savedKwhYr * 0.4; // typical grid emission factor (0.4 kg CO2 / kWh)

    return { hourlyAdaptivePct, savedPct, alwaysOnKwhYr, savedKwhYr, savedUsdYr, savedCo2KgYr };
  }, [poles, watts, hoursPerNight, ratePerKwh, profile]);

  return (
    <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
      {/* Left inputs */}
      <div className="lg:col-span-5 rounded-xl border border-white/10 bg-[#0f151f] p-6 flex flex-col justify-between gap-5">
        <div>
          <div className="flex flex-wrap gap-1.5 p-1 rounded-lg bg-[#080c12] border border-white/8 mb-6">
            {(Object.keys(OCCUPANCY_CURVES) as TrafficProfile[]).map((key) => {
              const active = profile === key;
              return (
                <button
                  key={key}
                  onClick={() => setProfile(key)}
                  className={`flex-1 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                    active ? 'bg-amber-500/20 text-amber-200 border border-amber-400/40' : 'text-slate-400 border border-transparent hover:text-white'
                  }`}
                >
                  {OCCUPANCY_CURVES[key].label}
                </button>
              );
            })}
          </div>

          <div className="flex flex-col gap-5">
            <label className="flex flex-col gap-1.5 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Streetlights on corridor</span>
                <span className="font-mono tabular-nums text-white">{poles} poles</span>
              </div>
              <input type="range" min={10} max={500} step={10} value={poles} onChange={(e) => setPoles(Number(e.target.value))} className="accent-amber-500 cursor-pointer" />
            </label>

            <label className="flex flex-col gap-1.5 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Wattage per LED fixture</span>
                <span className="font-mono tabular-nums text-white">{watts} W</span>
              </div>
              <input type="range" min={40} max={250} step={10} value={watts} onChange={(e) => setWatts(Number(e.target.value))} className="accent-amber-500 cursor-pointer" />
            </label>

            <label className="flex flex-col gap-1.5 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Night hours per day</span>
                <span className="font-mono tabular-nums text-white">{hoursPerNight} h</span>
              </div>
              <input type="range" min={6} max={14} step={0.5} value={hoursPerNight} onChange={(e) => setHoursPerNight(Number(e.target.value))} className="accent-amber-500 cursor-pointer" />
            </label>

            <label className="flex flex-col gap-1.5 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Electricity cost</span>
                <span className="font-mono tabular-nums text-white">${ratePerKwh.toFixed(2)} / kWh</span>
              </div>
              <input type="range" min={0.05} max={0.45} step={0.01} value={ratePerKwh} onChange={(e) => setRatePerKwh(Number(e.target.value))} className="accent-amber-500 cursor-pointer" />
            </label>
          </div>
        </div>

        <p className="text-[11px] text-slate-400 leading-relaxed">
          Assumes 18% EN 13201 standby floor, 88% average active target, and 0.4 kg CO₂ per kWh grid intensity. Adjust sliders for your city&apos;s real utility rate.
        </p>
      </div>

      {/* Right numbers + hourly bar chart */}
      <div className="lg:col-span-7 rounded-xl border border-white/10 bg-[#0d121a] p-6 flex flex-col justify-between gap-6">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 border-b border-white/8 pb-5">
          <div>
            <div className="text-xs text-slate-400">Power reduced</div>
            <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-amber-400">
              {stats.savedPct.toFixed(0)}%
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Energy saved / yr</div>
            <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-white">
              {Math.round(stats.savedKwhYr / 1000).toLocaleString()} MWh
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Cost saved / yr</div>
            <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-emerald-400">
              ${Math.round(stats.savedUsdYr).toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">CO₂ avoided / yr</div>
            <div className="mt-1 font-mono tabular-nums text-2xl font-semibold text-sky-300">
              {(stats.savedCo2KgYr / 1000).toFixed(1)} t
            </div>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs text-slate-400 mb-3">
            <span>Hourly power use: Always-On (100%) vs LumenPath Adaptive</span>
            <span className="font-mono text-slate-300">18:00 – 05:00</span>
          </div>
          <div className="grid grid-cols-12 gap-1.5 items-end h-[180px] pt-2">
            {HOURS.map((hr, i) => {
              const pct = stats.hourlyAdaptivePct[i];
              return (
                <div key={hr} className="flex flex-col items-center gap-1.5 h-full justify-end">
                  <div className="relative w-full h-[145px] rounded-t-sm bg-white/[0.06] overflow-hidden flex items-end">
                    <div
                      className="w-full rounded-t-sm bg-amber-500/85 transition-all duration-200"
                      style={{ height: `${Math.max(6, pct)}%` }}
                      title={`${hr}: ${Math.round(pct)}% adaptive power vs 100% always-on`}
                    />
                  </div>
                  <span className="font-mono text-[9.5px] text-slate-400">{hr.slice(0, 2)}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
