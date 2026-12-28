import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 3000);
const isProd = process.env.NODE_ENV === 'production';

// Strict allowlist of verified Transport for London JamCam IDs
const ALLOWED_JAMCAM_IDS = new Set([
  '00001.06511', // Victoria St / Wilton Rd
  '00001.06590', // Strand / Lancaster Place
  '00001.08858', // Oxford St / Orchard St
  '00001.07450', // Piccadilly Circus
]);

interface CctvClip {
  index: number;
  id: string;
  label: string;
  timestamp: string;
  url: string;
}

const CCTV_DATASET_API =
  'https://huggingface.co/api/datasets/EYEDOL/brb-traffic-videos_RESIZED/tree/main/normanniles1?limit=1000';
const CCTV_RESOLVE_BASE =
  'https://huggingface.co/datasets/EYEDOL/brb-traffic-videos_RESIZED/resolve/main/';
const CCTV_CACHE_MS = 60 * 60 * 1000;
let cctvCache: { fetchedAt: number; clips: CctvClip[] } | null = null;

async function startServer() {
  const app = express();

  app.get('/api/cctv-archive', async (_req, res) => {
    const now = Date.now();
    if (cctvCache && now - cctvCache.fetchedAt < CCTV_CACHE_MS) {
      res.setHeader('Cache-Control', 'public, max-age=1800');
      res.json({ clips: cctvCache.clips });
      return;
    }

    try {
      const upstream = await fetch(CCTV_DATASET_API);
      if (!upstream.ok) {
        res.status(upstream.status).json({ error: 'CCTV archive index unavailable' });
        return;
      }
      const items = (await upstream.json()) as { path: string; type: string; size?: number }[];
      const mp4s = items
        .filter((f) => f.type === 'file' && f.path.endsWith('.mp4'))
        .sort((a, b) => a.path.localeCompare(b.path));

      const clips: CctvClip[] = mp4s.map((f, index) => {
        const m = f.path.match(/(\d{4}-\d{2}-\d{2})-(\d{2})-(\d{2})-(\d{2})/);
        const label = m ? `${m[2]}:${m[3]}` : `Clip ${index + 1}`;
        const timestamp = m ? `${m[1]} ${m[2]}:${m[3]}:${m[4]}` : '';
        return {
          index,
          id: f.path.replace(/^.*\//, '').replace(/\.mp4$/, ''),
          label,
          timestamp,
          url: `${CCTV_RESOLVE_BASE}${encodeURI(f.path)}`,
        };
      });

      cctvCache = { fetchedAt: now, clips };
      res.setHeader('Cache-Control', 'public, max-age=1800');
      res.json({ clips });
    } catch {
      res.status(502).json({ error: 'Failed to load CCTV archive' });
    }
  });

  app.get('/api/jamcam/:id', async (req, res) => {
    const rawId = req.params.id.replace(/\.mp4$/i, '');
    if (!ALLOWED_JAMCAM_IDS.has(rawId)) {
      res.status(404).json({ error: 'Unknown camera id' });
      return;
    }

    const upstreamUrl = `https://s3-eu-west-1.amazonaws.com/jamcams.tfl.gov.uk/${rawId}.mp4`;
    const headers: Record<string, string> = {};
    if (req.headers.range) {
      headers.Range = String(req.headers.range);
    }

    try {
      const upstream = await fetch(upstreamUrl, { headers });
      if (!upstream.ok && upstream.status !== 206) {
        res.status(upstream.status).send('Camera feed unavailable');
        return;
      }

      res.status(upstream.status);
      res.setHeader('Content-Type', upstream.headers.get('content-type') || 'video/mp4');
      res.setHeader('Accept-Ranges', 'bytes');
      res.setHeader('Cache-Control', 'public, max-age=60');
      res.setHeader('Access-Control-Allow-Origin', '*');

      const contentLength = upstream.headers.get('content-length');
      if (contentLength) res.setHeader('Content-Length', contentLength);
      const contentRange = upstream.headers.get('content-range');
      if (contentRange) res.setHeader('Content-Range', contentRange);

      const arrayBuf = await upstream.arrayBuffer();
      res.end(Buffer.from(arrayBuf));
    } catch {
      res.status(502).send('Failed to fetch camera feed');
    }
  });

  if (!isProd) {
    const { createServer } = await import('vite');
    const vite = await createServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output missing');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`LumenPath listening on http://localhost:${PORT}`);
  });
}

void startServer();
