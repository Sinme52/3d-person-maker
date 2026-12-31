// Shows the full figure: turn, zoom, clips, vowels, gaze, skeleton.
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {cel, celled, outline, setToon, isToon, evenSkin, core} from './toon.js';

window.createImageBitmap = undefined;                 // the loader then reads pictures through <img>, which strict pages allow
const $ = id => document.getElementById(id), box = $('view'), still = matchMedia('(prefers-reduced-motion:reduce)').matches;
const R = new THREE.WebGLRenderer({antialias: true}); R.setPixelRatio(Math.min(devicePixelRatio, 2)); R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap; R.toneMapping = THREE.NeutralToneMapping; R.toneMappingExposure = 1.12; box.prepend(R.domElement);
const scene = new THREE.Scene(), ground = new THREE.Color('#cdc8c0'); scene.background = ground; scene.environment = new THREE.PMREMGenerator(R).fromScene(new RoomEnvironment(), .04).texture; scene.environmentIntensity = .55;
const key = new THREE.DirectionalLight('#fff4e6', 2.5), rim = new THREE.DirectionalLight('#dbe6ff', .9); key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -.0004; key.shadow.normalBias = .012; key.shadow.radius = 5; Object.assign(key.shadow.camera, {left: -1.1, right: 1.1, top: 1.1, bottom: -1.1, near: .5, far: 8}); key.target.position.set(0, .9, 0); rim.target.position.set(0, 1.1, 0); scene.add(key, key.target, rim, rim.target);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(12, 12), new THREE.ShadowMaterial({opacity: .32})); floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const cam = new THREE.PerspectiveCamera(24, 1, .05, 40), orbit = new OrbitControls(cam, R.domElement); orbit.enableDamping = true; orbit.maxDistance = 9; orbit.minDistance = .35; orbit.maxPolarAngle = 1.62;

const PLACES = (up, hand, boot, eye) => ({'全身': [0, .88 + up / 2, 26, 4.85 + up * 2], '横': [0, .88 + up / 2, 90, 4.85 + up * 2], '後ろ': [0, .88 + up / 2, 205, 4.85 + up * 2], '顔': [0, 1.59 + up, 24, .95], '目': [0, eye, 10, .42], '上半身': [0, 1.3 + up, 20, 2.2], '手': [...hand, 62, 1.1], '足もと': [0, .3, 38, boot]});
const CAST = {
  'ピアニスト': {file: 'pianist.bin', size: 15.7e6, about: '30歳のピアニスト。深緑のサテンのドレス。', moves: {'立つ': 'stand', '歩く': 'walk', '手を振る': 'wave', '作ったままの姿勢': ''}, views: PLACES(.02, [.28, .88], 1.8, 1.606)},
  '船長': {file: 'captain.bin', size: 15.5e6, about: '58歳の船長。紺のコートに革のブーツ。', moves: {'立つ': 'stand', '歩く': 'walk', '敬礼': 'salute', '作ったままの姿勢': ''}, views: PLACES(0, [.27, .82], 1.9, 1.573)},
  '飛行士': {file: 'pilot.bin', size: 15.5e6, about: '42歳の郵便飛行士。革のジャケットに羊毛の襟。', moves: {'立つ': 'stand', '歩く': 'walk', '手を振る': 'wave', '作ったままの姿勢': ''}, views: PLACES(.1, [.3, .87], 2.1, 1.692)},
  '山岳ガイド': {file: 'guide.bin', size: 15.5e6, about: '28歳の山岳ガイド。青緑のジャケットに登山靴。', moves: {'立つ': 'stand', '歩く': 'walk', '手を振る': 'wave', '作ったままの姿勢': ''}, views: PLACES(-.02, [.27, .8], 1.8, 1.565)},
  'ゾンビ': {file: 'zombie.bin', size: 15.9e6, about: '夜行列車の車掌だったゾンビ。破れた紺の制服に古い革靴。', moves: {'立つ': 'stand', '歩く': 'walk', '手を伸ばす': 'reach', '作ったままの姿勢': ''}, views: PLACES(.1, [.3, .87], 2.1, 1.691)},
};
const MOUTHS = {'閉じる': '', 'あ': 'A', 'い': 'I', 'う': 'U', 'え': 'E', 'お': 'O', '話す': '*'};
const FEELS = {'なし': '', '喜び': 'happy', '怒り': 'angry', '悲しみ': 'sad', '楽しみ': 'relaxed', '驚き': 'surprised'}; let feel = 'なし'; const felt = {};
// where the eyes look, in degrees: + to the figure's left (the right of the screen) and up
const GAZES = {'自然に動く': 'live', 'こちらを見る': 'you', '正面': [0, 0], '向かって左': [-28, 0], '向かって右': [28, 0], '上': [0, 18], '下': [0, -22], '閉じる': 'shut'};
let gaze = '自然に動く', eyes, dart = [0, 0], dartAt = 0, blinkAt = 1.5; const aim = [0, 0], LIM = [32, 20, 25], rad = Math.PI / 180, V = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0), SIDE = new THREE.Vector3(1, 0, 0), Q = new THREE.Quaternion();
let who, MOVES, VIEWS, mixer, clips = {}, action, move = '立つ', mouth = '閉じる', view = '全身', turn = false, boned = false, bones, talkers = [], t = 0; const now = {}, ready = {};
// how far the pose has carried the face from where it was made: a figure that hangs its head keeps its face in the picture
const carried = () => { const b = eyes?.head, o = new THREE.Vector3(); if (!b?.isBone) return o; let k; scene.traverse(m => { if (!k && m.isSkinnedMesh && m.skeleton.bones.includes(b)) k = m.skeleton; }); if (!k) return o; mixer.update(0); b.updateWorldMatrix(true, false); const at = eyes.L.position, p = new THREE.Vector3(0, at.y, at.z), rest = p.clone().applyMatrix4(k.boneInverses[k.bones.indexOf(b)].clone().invert()); return b.localToWorld(o.copy(p)).sub(rest); };
function look(n) { view = n; const [x, y, a, d] = VIEWS[n], r = a * Math.PI / 180, k = Math.max(1, .62 / cam.aspect), o = ['顔', '目'].includes(n) ? carried() : new THREE.Vector3(); orbit.target.set(x, y, 0).add(o); cam.position.set(x + Math.sin(r) * d * k, y + d * .05, Math.cos(r) * d * k).add(o); }
function play(n) { move = n; const next = clips[MOVES[n]], old = action; action = next && mixer.clipAction(next); if (old && old !== action) old.fadeOut(.35); if (action) action.reset().fadeIn(old ? .35 : 0).play(); }
function group(id, names, pick, on) { for (const n of names) { const b = document.createElement('button'); b.type = 'button'; b.id = id + '-' + $(id).children.length; b.textContent = n; b.on = () => on(n); b.addEventListener('click', () => { pick(n); mark(); }); $(id).append(b); } }
function mark() { for (const b of document.querySelectorAll('button')) b.setAttribute('aria-pressed', b.on()); }
function size() { const w = box.clientWidth, h = box.clientHeight; R.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
// a clip may open the jaw by itself (the zombie's groan): keep its value apart from what the mouth buttons ask for
function clip(dt) { for (const m of talkers) if ('A' in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary.A] = m.userData.own || 0; mixer.update(dt); for (const m of talkers) if ('A' in m.morphTargetDictionary) m.userData.own = mixer.stats.actions.inUse ? m.morphTargetInfluences[m.morphTargetDictionary.A] : 0; }
function step(dt) {
  t += dt; clip(dt); const say = MOUTHS[mouth], want = say === '*' ? 'AIUEOAEIOU'[Math.floor(t * 5.5) % 10] : say, pause = say === '*' && t % 3.4 > 2.7;
  for (const n of 'AIUEO') { now[n] = (now[n] || 0) + ((n === want && !pause ? .85 : 0) - (now[n] || 0)) * Math.min(1, dt * 13); for (const m of talkers) if (n in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[n]] = Math.max(now[n], n === 'A' ? m.userData.own || 0 : 0); }
  for (const n of Object.values(FEELS)) if (n) { felt[n] = (felt[n] || 0) + ((FEELS[feel] === n ? 1 : 0) - (felt[n] || 0)) * Math.min(1, dt * 9); for (const m of talkers) if (n in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[n]] = felt[n]; }
  see(dt);
}
function see(dt) {      // turn the eyeballs after the clip has set the body; the lids follow, and close now and then
  const g = GAZES[gaze], hd = eyes.head, live = g === 'live'; let want = Array.isArray(g) ? g : [0, 0];
  if (live) { if (t > dartAt) { const far = Math.random() < .35; dart = far ? [(Math.random() - .5) * 44, (Math.random() - .55) * 20] : [(Math.random() - .5) * 7, (Math.random() - .5) * 4]; if (far && Math.random() < .5) blinkAt = Math.min(blinkAt, t); dartAt = t + (far ? .5 + Math.random() : .9 + Math.random() * 1.8); } want = dart; }
  if (g === 'you') { hd.updateWorldMatrix(true, false); V.copy(cam.position); hd.worldToLocal(V); V.y -= eyes.L.position.y; V.z -= eyes.L.position.z; want = [Math.atan2(V.x, Math.max(.01, V.z)) / rad, Math.atan2(V.y, Math.hypot(V.x, V.z)) / rad]; if (V.z < 0) want = [0, 0]; }
  want = [Math.max(-LIM[0], Math.min(LIM[0], want[0])), Math.max(-LIM[2], Math.min(LIM[1], want[1]))]; const k = 1 - Math.exp(-dt * 38); aim[0] += (want[0] - aim[0]) * k; aim[1] += (want[1] - aim[1]) * k;
  for (const [n, s] of [['L', 1], ['R', -1]]) { const near = g === 'you' ? Math.atan2(eyes.L.position.x, Math.max(.3, V.z)) / rad : 0; eyes[n].quaternion.setFromAxisAngle(UP, Math.max(-21, Math.min(26, s * aim[0] - near)) * s * rad).multiply(Q.setFromAxisAngle(SIDE, -aim[1] * rad)); }
  if (t > blinkAt + .32) blinkAt = t + 1.6 + Math.random() * 3.6; const u = t - blinkAt, b = g === 'shut' ? 1 : u < 0 || !live && g !== 'you' ? 0 : u < .1 ? u / .1 : u < .14 ? 1 : Math.max(0, 1 - (u - .14) / .17);
  const w = {look_up: Math.max(0, aim[1]) / 20 * (1 - b), look_down: Math.max(0, -aim[1]) / 25 * (1 - b), blink_half: Math.min(2 * b, 2 - 2 * b), blink: Math.max(0, 2 * b - 1)};
  for (const m of talkers) for (const n in w) if (n in m.morphTargetDictionary) m.morphTargetInfluences[m.morphTargetDictionary[n]] = w[n];
}
// what the button アニメ調 (toon.js) makes of each material; see-through ones get no line
const KINDS = {face_picture: 'skin', face: 'skin', skin: 'skin', hair_picture: 'strands', hair_rim: 'strands', eye: 'eye', eye_corner: 'eye', mouth: 'eye', lashes: 'line', eye_shade: 'line'};
const inside = m => m.name.startsWith('mouth_lining');      // the lining of a coat has a material of the same name
const soft = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, bump = (a, b, x) => soft(a, a + .15, x) * (1 - soft(b - .15, b, x));
function drawn(m, e, lip) { const a = m.material, kind = inside(m) ? 'eye' : KINDS[a.name] || 'cloth', E = R.toneMappingExposure, g = m.geometry.attributes, face = a.name === 'face_picture';      // e: the left eye before any move; lip: how far above it the line of the lips lies, as a share of its distance from the middle
  if (face) { const k = new Float32Array(g.position.count * 2); for (let i = 0; i < g.position.count; i++) { const x = Math.abs(g.position.getX(i)) / e.x, y = (g.position.getY(i) - e.y) / e.x; if (g.normal.getZ(i) > 0) { k[i * 2] = .85 * (1 - soft(.6, 1, Math.hypot(x / .85, (y - lip) / .3))); k[i * 2 + 1] = bump(.2, 2.1, x) * bump(.18, 1.2, y); } } m.geometry.setAttribute('keep', new THREE.BufferAttribute(k, 2)); }      // brows and mouth
  if (!celled(a)) { cel(a, kind, E, face ? 'keep' : a.name === 'skin' ? 'none' : ''); if (kind === 'skin' && a.map) { const uv = []; for (let i = 0; i < g.uv.count; i += 3) if (!face || g.normal.getZ(i) > .5) uv.push(g.uv.getX(i), g.uv.getY(i)); evenSkin(a, a.map.image, uv); } }
  if (!a.transparent && kind !== 'eye' && kind !== 'line') outline(m, {exposure: E, back: kind === 'strands' ? .009 : .003}); }
function draw() { if (isToon()) { eyes.head.updateWorldMatrix(true, false); const s = eyes.L.position; V.set(0, s.y + .01, s.z - .075); eyes.head.localToWorld(V); core.value.set(V.x, V.y, V.z, .118); }
  const d = cam.position.clone().sub(orbit.target).setY(0).normalize(), s = new THREE.Vector3(d.z, 0, -d.x); key.position.set(0, 2.9, 0).addScaledVector(d, 2.2).addScaledVector(s, -1.7); rim.position.set(0, 2.2, 0).addScaledVector(d, -2).addScaledVector(s, 1.8); R.render(scene, cam); }
async function read(url, total) {
  const r = await fetch(url); if (!r.ok) throw Error(r.status); const parts = []; let n = 0; const s = r.body.getReader();
  for (;;) { const {done, value} = await s.read(); if (done) break; parts.push(value); n += value.length; $('bar').value = Math.min(1, n / total); $('note').textContent = `読み込んでいます(${(n / 1e6).toFixed(1)} MB)`; }
  const b = new Uint8Array(await new Blob(parts).arrayBuffer()); if (b[0] !== 0x1f) return b.buffer;      // already unpacked on the way
  return new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
}
async function load(n) {
  const c = CAST[n], g = await new GLTFLoader().parseAsync(await read(c.file, c.size), ''), o = {scene: g.scene, clips: {}, talkers: [], mixer: new THREE.AnimationMixer(g.scene), eyes: {L: g.scene.getObjectByName('eyeL'), R: g.scene.getObjectByName('eyeR'), head: g.scene.getObjectByName('head').isBone ? g.scene.getObjectByName('head') : g.scene.getObjectByName('eyeL').parent}};
  g.scene.traverse(m => { if (!m.isMesh) return; m.frustumCulled = false; m.receiveShadow = m.name !== 'eye_shade'; m.castShadow = m.receiveShadow && m.name !== 'eye_corners' && !m.material.transparent; if (m.morphTargetDictionary) o.talkers.push(m); if (m.material.map) m.material.map.anisotropy = 8; });
  const meshes = []; g.scene.traverse(m => { if (m.isMesh) meshes.push(m); }); g.scene.updateMatrixWorld(true); const e = o.eyes.L.getWorldPosition(new THREE.Vector3()); let lip = -2.1, z = -1e9; for (const m of meshes) if (inside(m)) { const p = m.geometry.attributes.position; for (let i = 0; i < p.count; i++) if (Math.abs(p.getX(i)) < .006 && p.getZ(i) > z) { z = p.getZ(i); lip = (p.getY(i) - e.y) / e.x; } } for (const m of meshes) drawn(m, e, lip);
  for (const a of g.animations) o.clips[a.name] = a;
  o.bones = new THREE.SkeletonHelper(g.scene); o.bones.material.depthTest = false; o.bones.material.color.set('#b8172c'); o.bones.material.vertexColors = false; scene.add(g.scene, o.bones); return o;
}
async function meet(n) {      // bring one person on, send the others off
  $('wait').hidden = !!ready[n]; $('bar').value = 0; const o = ready[n] ||= await load(n); $('wait').hidden = true; who = n; for (const k in ready) ready[k].scene.visible = ready[k].bones.visible = false;
  if (action) action.stop(); action = null; ({mixer, clips, bones, talkers, eyes} = o); o.scene.visible = true; bones.visible = boned; const c = CAST[n]; MOVES = c.moves; VIEWS = c.views; $('name').textContent = n; $('about').textContent = c.about;
  $('feels').hidden = !talkers.some(m => 'happy' in m.morphTargetDictionary);
  $('moves').querySelectorAll('button').forEach(b => b.remove()); group('moves', Object.keys(MOVES), play, k => move === k); play(MOVES[move] === undefined ? '立つ' : move); if (view) look(view); mark();
}
const failed = e => { $('wait').hidden = false; $('note').textContent = '読み込めませんでした。ページを開き直してください。'; $('bar').hidden = true; console.error(e); };
try {
  const asked = decodeURIComponent(location.hash.slice(1).split('-')[0]), first = CAST[asked] ? asked : Object.keys(CAST)[0]; let busy = false; size(); await meet(first);
  group('cast', Object.keys(CAST), async n => { if (busy || n === who) return; busy = true; try { await meet(n); } catch (e) { failed(e); } busy = false; }, n => who === n);
  group('mouths', Object.keys(MOUTHS), n => mouth = n, n => mouth === n); group('feels', Object.keys(FEELS), n => feel = n, n => feel === n); group('gazes', Object.keys(GAZES), n => { gaze = n; dartAt = 0; }, n => gaze === n); group('views', Object.keys(VIEWS), look, n => view === n);
  group('extra', ['アニメ調', '骨', '回し続ける'], n => n === 'アニメ調' ? setToon(!isToon()) : n === '骨' ? bones.visible = boned = !boned : turn = !turn, n => n === 'アニメ調' ? isToon() : n === '骨' ? boned : turn);
  mark(); addEventListener('resize', size); new ResizeObserver(size).observe(box); orbit.addEventListener('start', () => { view = ''; mark(); });
  let last = performance.now(); const loop = n => { const dt = Math.min(.05, (n - last) / 1000); last = n; step(dt); orbit.autoRotate = turn && !still; orbit.autoRotateSpeed = 2.4; orbit.update(); draw(); requestAnimationFrame(loop); };
  window.figure = {toon: v => { setToon(v); mark(); }, feel: n => { feel = n; mark(); for (let i = 0; i < 60; i++) step(.02); }, scene, cam, orbit, play, meet, look, step, draw, size, gaze: n => { gaze = n; mark(); for (let i = 0; i < 30; i++) see(.02); }, set: (m, k) => { mouth = m; mark(); for (let i = 0; i < 40; i++) step(.02); }, at: (n, s) => { move = n; mixer.stopAllAction(); action = clips[MOVES[n]] && mixer.clipAction(clips[MOVES[n]]); if (action) { action.reset().play(); clip(0); action.time = s; clip(0); } }};
  if (!location.hash.includes('still')) requestAnimationFrame(loop);
} catch (e) { failed(e); }
