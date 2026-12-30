import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const html = fs.readFileSync(path.join(ROOT, 'bench/webgpu_bench.html'), 'utf8');

let resolved = false;
const server = http.createServer((req, res) => {
  if (req.method === 'GET' && req.url === '/') {
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end(html);
  } else if (req.method === 'POST' && req.url === '/log') {
    let body = ''; req.on('data', (c) => body += c);
    req.on('end', () => { res.writeHead(200); res.end('ok'); console.log('[PAGE]', body); });
  } else if (req.method === 'POST' && req.url === '/result') {
    let body = '';
    req.on('data', (c) => body += c);
    req.on('end', () => {
      res.writeHead(200); res.end('ok');
      if (!resolved) {
        resolved = true;
        const parsed = JSON.parse(body);
        console.log('=== WEBGPU BENCHMARK RESULT (AMD Radeon 890M Vulkan RADV) ===');
        if (parsed.error) console.error('ERROR:', parsed.error);
        console.log('Features:', parsed.info?.features?.join(', '));
        for (const r of parsed.results || []) {
          if (r.wall_ms !== undefined) {
            console.log(`  ${r.label.padEnd(36)} | wall=${r.wall_ms.toFixed(2).padStart(6)}ms (${String(r.wall_gmacs).padStart(6)} GMAC/s) | gpu=${(r.gpu_ms ?? 0).toFixed(2).padStart(6)}ms (${String(r.gpu_gmacs ?? 0).padStart(6)} GMAC/s)`);
          } else {
            console.log(`  ${r.label.padEnd(36)} | wall=${r.wall_ms_per_step.toFixed(3)}ms (${String(r.wall_tps).padStart(5)} st/s) | gpu=${(r.gpu_ms_per_step ?? 0).toFixed(3)}ms (${String(r.gpu_tps ?? 0).padStart(5)} st/s)`);
          }
        }
        fs.writeFileSync(path.join(ROOT, 'bench/webgpu_results.json'), JSON.stringify(parsed, null, 2));
        cleanup(0);
      }
    });
  } else {
    res.writeHead(404); res.end();
  }
});

let ff = null;
const profileDir = path.join(ROOT, 'build/ff_wgpu_profile');
fs.mkdirSync(profileDir, { recursive: true });
fs.writeFileSync(path.join(profileDir, 'user.js'), `
user_pref("dom.webgpu.enabled", true);
user_pref("gfx.webgpu.ignore-blocklist", true);
user_pref("gfx.webrender.all", true);
user_pref("layers.acceleration.force-enabled", true);
user_pref("privacy.reduceTimerPrecision", false);
`);

function cleanup(code) {
  if (ff) { try { ff.kill('SIGTERM'); } catch {} }
  server.close();
  process.exit(code);
}

server.listen(0, '127.0.0.1', () => {
  const port = server.address().port;
  const url = `http://127.0.0.1:${port}/`;
  console.log(`Serving WebGPU bench at ${url} via Firefox 162 headless...`);
  ff = spawn('firefox', ['--headless', '--no-remote', '--profile', profileDir, url], { stdio: ['ignore', 'ignore', 'pipe'] });
  ff.stderr.on('data', (d) => {
    const s = d.toString();
    if (s.includes('ERROR') || s.includes('Shader') || s.includes('WebGPU') || s.includes('validation')) process.stderr.write(s);
  });
  setTimeout(() => {
    if (!resolved) {
      console.error('WebGPU benchmark timed out after 45s');
      cleanup(1);
    }
  }, 45000);
});
