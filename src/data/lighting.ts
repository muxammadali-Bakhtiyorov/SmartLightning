export const LIGHTING_PROFILES = [
  {
    user: 'Empty street floor',
    target: '18%',
    lead: 'Standby',
    hold: 'Continuous',
    note: 'Baseline visibility aligned with EN 13201 walkway safety.',
  },
  {
    user: 'Person walking',
    target: '78%',
    lead: '1.8 s ahead',
    hold: '3.0 s fade',
    note: 'Warm illumination pool tracks walking pace across crosswalks.',
  },
  {
    user: 'Bicycle',
    target: '88%',
    lead: '2.6 s ahead',
    hold: '3.0 s fade',
    note: 'Pre-lights the next pole early enough for typical cycling speed.',
  },
  {
    user: 'E-Scooter',
    target: '88%',
    lead: '2.8 s ahead',
    hold: '3.0 s fade',
    note: 'Extended forward horizon for compact, quick micro-mobility.',
  },
  {
    user: 'Motorcycle',
    target: '94%',
    lead: '3.4 s ahead',
    hold: '3.0 s fade',
    note: 'Long-range activation ahead of fast two-wheeled traffic.',
  },
  {
    user: 'Car',
    target: '96%',
    lead: '3.8 s ahead',
    hold: '3.0 s fade',
    note: 'Full roadway illumination well before entering each zone.',
  },
];

export const CLASS_DISPLAY: Record<
  string,
  { label: string; color: string; targetDimPct: number; leadSec: number }
> = {
  person: { label: 'Person', color: '#38bdf8', targetDimPct: 78, leadSec: 1.8 },
  bicycle: { label: 'Bicycle', color: '#34d399', targetDimPct: 88, leadSec: 2.6 },
  scooter: { label: 'E-Scooter', color: '#a78bfa', targetDimPct: 88, leadSec: 2.8 },
  motorcycle: { label: 'Motorcycle', color: '#fb923c', targetDimPct: 94, leadSec: 3.4 },
  car: { label: 'Car', color: '#fbbf24', targetDimPct: 96, leadSec: 3.8 },
  bus: { label: 'Bus', color: '#fbbf24', targetDimPct: 96, leadSec: 3.8 },
  truck: { label: 'Truck', color: '#fbbf24', targetDimPct: 96, leadSec: 3.8 },
};
