// A page that shows the figure: turn, zoom, expressions, vowels, poses. pack_viewer.mjs makes one offline file of it.
import * as THREE from 'three';
import {GLTFLoader} from 'three/examples/jsm/loaders/GLTFLoader.js';
import {OrbitControls} from 'three/examples/jsm/controls/OrbitControls.js';
import {VRMLoaderPlugin} from '@pixiv/three-vrm';

window.createImageBitmap = undefined;                             // makes the loader read pictures through <img>, which strict pages allow
const $ = id => document.getElementById(id), D = Math.PI / 180;
const FACES = {'ふつう': {}, '笑顔': {happy: 1}, '怒り': {angry: 1}, '悲しい': {sad: 1}, '驚き': {surprised: 1}, 'おだやか': {relaxed: 1}, 'ウインク': {blinkLeft: 1}};
const VOWELS = {'あ': 'aa', 'い': 'ih', 'う': 'ou', 'え': 'ee', 'お': 'oh'};
// where the eyes look, in degrees: + to the figure's left (the right of the screen) and up
const GAZES = {'自然に動く': 'live', 'こちらを見る': 'you', '正面': [0, 0], '向かって左': [-35, 0], '向かって右': [35, 0], '上': [0, 25], '下': [0, -25], '閉じる': 'shut'};
// turns in degrees round x, y, z, on top of the pose the figure was modelled in
const POSES = {
  '立つ': {leftUpperArm: [0, 0, -24], rightUpperArm: [0, 0, 24]},
  '手を振る': {rightUpperArm: [0, 0, -68], rightLowerArm: [0, 0, -78], leftUpperArm: [0, 0, -24], head: [0, 0, 6], spine: [0, 0, -3]},
  '歩く': {leftUpperArm: [0, 0, -22], rightUpperArm: [0, 0, 22]},
  '座る': {leftUpperLeg: [-82, 0, 4], leftLowerLeg: [84, 0, 0], rightUpperLeg: [-82, 0, -4], rightLowerLeg: [84, 0, 0], leftUpperArm: [-50, 0, -30], rightUpperArm: [-50, 0, 30], leftLowerArm: [-22, 0, -10], rightLowerArm: [-22, 0, 10]},
  'うなずく': {neck: [16, 0, 0], head: [16, 0, 0]}, '見上げる': {neck: [-14, 0, 0], head: [-14, 0, 0]}, '振り向く': {neck: [0, 24, 0], head: [0, 34, 0]}, 'かしげる': {neck: [0, 0, 12], head: [0, 0, 12]},
  'A字': {}, 'T字': null};
for (const n of ['うなずく', '見上げる', '振り向く', 'かしげる']) Object.assign(POSES[n], POSES['立つ']);
const R = new THREE.WebGLRenderer({antialias: true}); R.setPixelRatio(Math.min(devicePixelRatio, 2)); $('view').append(R.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color('#d9dade');
const key = new THREE.DirectionalLight(0xffffff, Math.PI * .88), cam = new THREE.PerspectiveCamera(22, 1, .05, 50), orbit = new OrbitControls(cam, R.domElement); scene.add(key, key.target, new THREE.AmbientLight(0xffffff, .38));
const floor = new THREE.Mesh(new THREE.CircleGeometry(.55, 48), new THREE.MeshBasicMaterial({color: '#c6c8cf'})); floor.rotation.x = -Math.PI / 2; floor.position.y = -.002; scene.add(floor);
let vrm, bones, inside = 'ふつう', rest, face = 'ふつう', pose = '立つ', talk = '', chatter = false, t = 0, next = 2, turn = false, near = '全身', head = 1.383; const now = {};
let gaze = '自然に動く', dart = [0, 0], dartAt = 0, eyes = 1.42; const aim = [0, 0], V = new THREE.Vector3();

function look(n) {
  near = n; const [h, x, y, z] = n === '目' ? [eyes, .06, .01, .34 * Math.max(1, 1.4 / cam.aspect)] : n === '顔' ? [head + .017, .45, .04, 1.25] : [head * .593, 1.4, .28, 4.6 * Math.max(1, head / 1.4)]; orbit.target.set(0, h, 0); cam.position.set(x, h + y, z);
}
// The file holds the four gazes as shapes that carry irises and lids along (lookUp, lookDown, lookLeft, lookRight); yaw and pitch of vrm.lookAt mix them.
function see(dt) {
  const g = GAZES[gaze], L = vrm.lookAt; let want = Array.isArray(g) ? g : [0, 0];
  if (g === 'live') { if (t > dartAt) { const far = Math.random() < .4; dart = far ? [(Math.random() - .5) * 56, (Math.random() - .55) * 32] : [(Math.random() - .5) * 10, (Math.random() - .5) * 6]; if (far && Math.random() < .4) next = Math.min(next, t); dartAt = t + (far ? .5 + Math.random() : .9 + Math.random() * 1.8); } want = dart; }
  if (g === 'you') { L.getLookAtWorldPosition(V); const o = cam.position.clone().sub(V).applyQuaternion(L.getLookAtWorldQuaternion(new THREE.Quaternion()).invert()); want = o.z > 0 ? [Math.atan2(o.x, o.z) / D, Math.atan2(o.y, Math.hypot(o.x, o.z)) / D] : [0, 0]; }
  for (const i of [0, 1]) aim[i] += (Math.max(-35, Math.min(35, want[i])) - aim[i]) * Math.min(1, dt * 24);
  L.yaw = aim[0]; L.pitch = -aim[1];
}
function size() { const e = $('view'), w = e.clientWidth, h = e.clientHeight; R.setSize(w, h); cam.aspect = w / h; cam.updateProjectionMatrix(); }
function buttons(id, names, pick, on) {
  for (const n of names) { const b = document.createElement('button'); b.textContent = n; b.addEventListener('click', () => { pick(n); mark(); }); b.dataset.on = ''; b.is = () => on(n); $(id).append(b); }
}
// what is under the skin: the figure's skin turns to glass, clothes and hair go, the skeleton shows
const INSIDE = ['ふつう', '骨', '骨と首の筋肉'], glass = new THREE.MeshLambertMaterial({color: '#f0b9a0', transparent: true, opacity: .3, depthWrite: false});
function layers(n) {
  inside = n; const open = n !== 'ふつう'; bones.scene.visible = open; bones.scene.traverse(o => { if (o.isMesh && [].concat(o.material).some(m => /^muscle/.test(m.name))) o.visible = n === '骨と首の筋肉'; });
  vrm.scene.traverse(o => { if (!o.isMesh) return; const m = o.userData.own ??= o.material, skin = [].concat(m).some(k => /^skin/.test(k.name)); o.visible = !open || skin; o.material = open && skin ? (Array.isArray(m) ? m.map((k, i) => i ? NONE : glass) : glass) : m; });
}
const NONE = new THREE.MeshBasicMaterial({visible: false});
function mark() { for (const b of document.querySelectorAll('button')) if (b.is) b.setAttribute('aria-pressed', b.is()); }
function step(dt) {
  t += dt; const E = vrm.expressionManager, want = {...FACES[face]};
  const say = chatter ? 'あいうえお'[Math.floor(t * 5) % 5] : talk; if (say) want[VOWELS[say]] = .85;
  if (t > next) { const k = (t - next) / .16; if (k > 1) next = t + 2 + Math.random() * 3; else if (face === 'ふつう' || face === '悲しい') want.blink = Math.sin(k * Math.PI); }
  if (GAZES[gaze] === 'shut' && !want.happy) { for (const n of ['angry', 'sad', 'relaxed', 'surprised', 'blinkLeft']) delete want[n]; want.blink = 1; }
  for (const n in E.expressionMap) if (!/^look/.test(n)) { now[n] = (now[n] || 0) + ((want[n] || 0) - (now[n] || 0)) * Math.min(1, dt * (n === 'blink' ? 40 : 14)); E.setValue(n, now[n]); }
  see(dt); const p = {...(POSES[pose] || {})}; let hips = 0;
  if (pose === '歩く') { const s = Math.sin(t * 5.2), a = 26 * s, k = v => 6 + 34 * Math.max(0, v); Object.assign(p, {leftUpperLeg: [-a, 0, 0], rightUpperLeg: [a, 0, 0], leftLowerLeg: [k(-Math.cos(t * 5.2)), 0, 0], rightLowerLeg: [k(Math.cos(t * 5.2)), 0, 0], spine: [2, 4 * s, 0]}); p.leftUpperArm = [a * .9, 0, -22]; p.rightUpperArm = [-a * .9, 0, 22]; hips = -.012 * Math.abs(s); }
  if (pose === '手を振る') p.rightLowerArm = [0, 0, -70 - 14 * Math.sin(t * 7)];
  if (pose === '座る') hips = -.33;
  const br = Math.sin(t * 1.7); p.chest = [br * .7, 0, 0];
  for (const one of bones ? [vrm, bones] : [vrm]) {
    const H = one.humanoid;
    for (const b in H.humanBones) { const n = H.getNormalizedBoneNode(b); if (!n || /Eye/.test(b)) continue; const q = new THREE.Quaternion(); if (POSES[pose]) { if (rest[b]) q.fromArray(rest[b]); if (p[b]) q.premultiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(...p[b].map(v => v * D)))); } n.quaternion.slerp(q, Math.min(1, dt * 12)); }
    one.scene.position.y += (hips - one.scene.position.y) * Math.min(1, dt * 12); one.update(dt);
  }
}
let last = performance.now();
function frame(n) { const dt = Math.min(.05, (n - last) / 1000); last = n; step(dt); orbit.autoRotate = turn; orbit.autoRotateSpeed = 3; orbit.update(); const d = cam.position.clone().sub(orbit.target).setY(0).normalize(), s = new THREE.Vector3(d.z, 0, -d.x); key.position.copy(d).addScaledVector(s, -.35).add(new THREE.Vector3(0, .55, 0)).multiplyScalar(5); R.render(scene, cam); requestAnimationFrame(frame); }

(async () => {
  const l = new GLTFLoader(); l.register(p => new VRMLoaderPlugin(p));
  const load = async e => { const z = new Blob([Uint8Array.from(atob(e.textContent.trim()), c => c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip')), g = await l.parseAsync(await new Response(z).arrayBuffer(), ''); g.scene.traverse(o => { o.frustumCulled = false; }); return g; };
  // several figures: each is unpacked when it is first asked for
  const cast = new Map([...document.querySelectorAll('script.figure')].map(e => [e.dataset.name, {e, skeleton: e.nextElementSibling?.matches('script.skeleton') ? e.nextElementSibling : null}])); let who, busy = false;
  const show = async n => {
    if (busy || n === who) return; busy = true; const c = cast.get(n); if (!c.vrm) { const g = await load(c.e); c.vrm = g.userData.vrm; c.rest = g.parser.json.extras.apose; if (c.skeleton) c.bones = (await load(c.skeleton)).userData.vrm; }
    for (const o of [vrm, bones]) if (o) scene.remove(o.scene); ({vrm, bones, rest} = c); who = n; for (const o of [vrm, bones]) if (o) scene.add(o.scene); if (bones) layers(inside); const p = new THREE.Vector3(); vrm.humanoid.getNormalizedBoneNode('head').getWorldPosition(p); head = p.y; vrm.lookAt.autoUpdate = false; vrm.lookAt.target = null; vrm.humanoid.getRawBoneNode('leftEye').getWorldPosition(p); eyes = p.y - .018; busy = false; look(near); mark();
  };
  const names = [...cast.keys()]; await show(names[0]); if (names.length > 1) buttons('cast', names, show, n => who === n);
  if (bones) buttons('inside', INSIDE, layers, n => inside === n);
  buttons('faces', Object.keys(FACES), n => { face = n; }, n => face === n); buttons('talk', [...Object.keys(VOWELS), '続けて話す'], n => { chatter = n === '続けて話す' && !chatter; talk = n === '続けて話す' || talk === n ? '' : n; }, n => n === '続けて話す' ? chatter : talk === n);
  buttons('gazes', Object.keys(GAZES), n => { gaze = n; dartAt = 0; }, n => gaze === n); buttons('poses', Object.keys(POSES), n => { pose = n; }, n => pose === n); buttons('camera', ['全身', '顔', '目', '回す'], n => { if (n === '回す') turn = !turn; else look(n); }, n => n === '回す' ? turn : near === n);
  mark(); size(); look('全身'); addEventListener('resize', size); orbit.enableDamping = true; orbit.minDistance = .2; orbit.maxDistance = 9; $('wait').remove(); requestAnimationFrame(frame);
})();
