// Serves the editor from disk, with three.js from ./vendor and saved faces kept as one JSON file.
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import {fileURLToPath} from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url));
export const EDITOR = [path.join(HERE, '../assets/editor'), path.join(HERE, '../../../../editor')].find(d => fs.existsSync(path.join(d, 'face.glb')));
const TYPE = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript', '.png': 'image/png', '.jpg': 'image/jpeg', '.json': 'application/json', '.glb': 'model/gltf-binary'};

// stands in for claude.ai's page database, so that saving works on a local copy too
const SHIM = `<script>(() => { const L = []; let S = {}; const J = {method: 'POST', headers: {'content-type': 'application/json'}};
const snap = (id, d) => ({id, exists: !!d, data: () => d}), fire = () => L.forEach(f => f()), send = async (k, d) => { const r = await fetch('/store', {...J, body: JSON.stringify([k, d])}); if (!r.ok) throw Error(r.status); S = await r.json(); fire(); };
const pull = () => fetch('/store').then(r => r.json()).then(d => { if (JSON.stringify(d) !== JSON.stringify(S)) { S = d; fire(); } }).catch(() => {});
const db = {doc: q => ({set: d => send(q, d), delete: () => send(q, null), onSnapshot: f => { const g = () => f(snap(q.split('/').pop(), S[q])); L.push(g); g(); }}),
  collection: c => ({onSnapshot: f => { const g = () => f({docs: Object.keys(S).filter(k => k.startsWith(c + '/')).map(k => snap(k.split('/')[1], S[k]))}); L.push(g); g(); }})};
window.claude = {use: async n => { if (n !== 'db') return null; await pull(); setInterval(pull, 2000); return db; }}; })();</script>`;

export const serve = (port = 0, store = null) => new Promise((ok, no) => {
  if (!EDITOR) return no(Error('The editor files (assets/editor/face.glb) are missing. Reinstall the skill.'));
  const read = () => { try { return JSON.parse(fs.readFileSync(store, 'utf8')); } catch (e) { if (store && fs.existsSync(store)) throw e; return {}; } };
  const s = http.createServer(async (q, r) => { try {
    const u = decodeURIComponent(q.url.split('?')[0]), own = 'http://' + q.headers.host;
    if (!/^(localhost|127\.0\.0\.1)(:|$)/.test(q.headers.host || '')) { r.writeHead(403); return r.end(); }
    if (u === '/store') { if (q.method === 'POST') { if (q.headers.origin !== own || !store) { r.writeHead(403); return r.end(); }
        let b = ''; for await (const c of q) b += c; const [k, d] = JSON.parse(b), all = read(); if (!/^(faces|state)\/[\w-]+$/.test(k)) { r.writeHead(400); return r.end(); } if (d) all[k] = d; else delete all[k];
        fs.writeFileSync(store + '.tmp', JSON.stringify(all, null, 1)); fs.renameSync(store + '.tmp', store); }
      r.writeHead(200, {'content-type': TYPE['.json']}); return r.end(JSON.stringify(store ? read() : {})); }
    if (store && /^\/(skins\/[\w-]+\.jpg|(hairs|wears)\/[\w-]+\.glb)$/.test(u)) { const f = path.join(path.dirname(store), u); if (fs.existsSync(f)) { r.writeHead(200, {'content-type': TYPE[path.extname(f)], 'cache-control': 'no-cache'}); return r.end(fs.readFileSync(f)); } }
    const [root, rel] = u.startsWith('/vendor/') || u === '/bridge.js' ? [HERE, u.slice(1)] : [EDITOR, u === '/' ? 'index.html' : u.slice(1)], f = path.resolve(root, rel);
    if (!f.startsWith(path.resolve(root) + path.sep) || !fs.existsSync(f) || !fs.statSync(f).isFile()) { r.writeHead(404); return r.end(); }
    let body = fs.readFileSync(f); if (rel === 'index.html') body = body.toString().replaceAll('https://cdn.jsdelivr.net/npm/three@0.170.0/', '/vendor/three/').replace('<script type="importmap">', () => (store ? SHIM : '') + '<script type="importmap">');
    r.writeHead(200, {'content-type': TYPE[path.extname(f)] || 'application/octet-stream', 'cache-control': 'no-cache'}); r.end(body);
  } catch (e) { r.writeHead(500); r.end(String(e.message)); } });
  s.on('error', no); s.listen(port, '127.0.0.1', () => ok({url: `http://localhost:${s.address().port}/`, close: () => s.close()})); });
