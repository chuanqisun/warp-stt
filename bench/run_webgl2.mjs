import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const html = fs.readFileSync(path.join(ROOT, 'bench/webgl2_bench.html'), 'utf8');

let resolved = false;
const server = http.createServer((req, res) => {
  if (req.method === 'GET' && req.url === '/') {
    res.writeHead(200, { 'content-type': 'text/html' });
    res.end(html);
  } else if (req.method === 'POST' && req.url === '/result') {
    let body = '';
    req.on('data', (c) => body += c);
    req.on('end', () => {
      res.writeHead(200); res.end('ok');
      if (!resolved) {
        resolved = true;
        console.log('=== WEBGL2 BENCHMARK RESULT ===');
        console.log(body);
        fs.writeFileSync(path.join(ROOT, 'bench/webgl2_results.json'), body);
        cleanup(0);
      }
    });
  } else {
    res.writeHead(404); res.end();
  }
});

let ff = null;
const profileDir = path.join(ROOT, 'build/ff_profile');
fs.mkdirSync(profileDir, { recursive: true });
// Enable hardware WebGL2 in headless Firefox if available
fs.writeFileSync(path.join(profileDir, 'user.js'), `
user_pref("webgl.force-enabled", true);
user_pref("layers.acceleration.force-enabled", true);
user_pref("gfx.webrender.all", true);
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
  console.log(`Serving WebGL2 bench at ${url} via Firefox headless...`);
  ff = spawn('firefox', ['--headless', '--no-remote', '--profile', profileDir, url], { stdio: 'ignore' });
  setTimeout(() => {
    if (!resolved) {
      console.error('WebGL2 benchmark timed out after 25s');
      cleanup(1);
    }
  }, 25000);
});
