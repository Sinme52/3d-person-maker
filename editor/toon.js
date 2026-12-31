// Drawn like an animated film, on or off: light in clear steps with a shade colour of its own, simplified pictures, lines around every part.
// The same file serves the face editor (editor/) and the page of the full figures (model/figure/viewer/): keep both copies alike.
import * as THREE from 'three';

const on = {value: 0}, view = {value: new THREE.Vector2(1, 1)}, sets = [], done = new WeakMap();      // done: material -> its uniforms (not in userData, which would go into an exported GLB)
export const core = {value: new THREE.Vector4(0, 0, 0, 0)};      // the middle of the head in the scene and its radius: skin is lit as if the head were that round, so nose and wrinkles break the shade up less

const HEAD = `uniform float toonOn; uniform vec4 toonCore; uniform vec3 toonShade, toonDeep; uniform vec4 toonTune, toonMean; uniform vec3 toonEven;
vec3 toonVivid(vec3 c, float k) { return max(vec3(0.), mix(vec3(dot(c, vec3(.2126, .7152, .0722))), c, k)); }
// a picture in fewer, flatter patches: of the four corners around a point the calmest one gives the colour, so edges stay sharp. keep: x 1 where the picture stays as it is (lips), y 0 where nothing in it matters (cheeks)
vec3 toonFlat(sampler2D t, vec2 uv, vec3 raw, vec2 keep) { if (toonOn < .5 || toonTune.w < .01) return raw; vec2 p = toonTune.w / vec2(textureSize(t, 0)); float l = max(0., log2(toonTune.w)), best = 1e9; vec3 o = raw;
  for (int s = 0; s < 4; s++) { vec2 g = vec2(s < 2 ? -1. : 1., (s & 1) == 0 ? -1. : 1.); vec3 m = vec3(0.), q = vec3(0.);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { vec3 c = textureLod(t, uv + g * vec2(i, j) * p, l).rgb; m += c; q += c * c; }
    m /= 9.; q = q / 9. - m * m; float v = q.r + q.g + q.b; if (v < best) { best = v; o = m; } }
  if (toonEven.x > 0.) { vec3 lo = max(textureLod(t, uv, toonEven.x).rgb, vec3(.004)), even = mix(lo, toonMean.rgb, toonMean.a), k = o / lo; float y = dot(k, vec3(.2126, .7152, .0722)); vec3 h = abs(k / max(y, .01) - 1.); o = mix(even, o, max(keep.x, keep.y * max(smoothstep(toonEven.y, toonEven.y + .16, abs(y - 1.)), smoothstep(toonEven.z, toonEven.z + .1, max(h.r, max(h.g, h.b)))))); }      // small differences from the colour around are left out; brows, lips and strands stay
  return o; }
float toonStep(float e, float x) { float w = max(fwidth(x), .004); return smoothstep(e - w, e + w, x); }
`;
const BODY = exposure => `if (toonOn > .5) { vec3 c = toonVivid(diffuseColor.rgb, 1.18), N = normalize(mix(nonPerturbedNormal, normal, .3)), V = normalize(vViewPosition);
#if NUM_DIR_LIGHTS > 0
  vec3 L = directionalLights[0].direction;
#else
  vec3 L = normalize(vec3(-.45, .5, .75));
#endif
  if (toonTune.x > 0. && toonCore.w > 0.) { vec3 r = -vViewPosition - (viewMatrix * vec4(toonCore.xyz, 1.)).xyz; float d = length(r) / toonCore.w; N = normalize(mix(N, r / max(length(r), 1e-5), toonTune.x * (1. - smoothstep(1.15, 1.6, d)))); }
  float lit = 1.;
#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
  if (receiveShadow) lit = smoothstep(.35, .6, getShadow(directionalShadowMap[0], directionalLightShadows[0].shadowMapSize, directionalLightShadows[0].shadowIntensity, directionalLightShadows[0].shadowBias, directionalLightShadows[0].shadowRadius, vDirectionalShadowCoord[0]));
#endif
  float d = dot(N, L), a = toonStep(.16, d) * lit, b = toonStep(-.34, d), up = dot(N, V), rough = roughnessFactor, metal = metalnessFactor;
  vec3 o = mix(mix(c * toonDeep, c * toonShade, b), c * 1.06 + toonTune.z * .006, a);
  float h = pow(max(0., dot(N, normalize(L + V))), mix(120., 10., rough));
  o += (metal > .4 ? c * 1.1 + .12 : mix(c, vec3(1.), .35) * .55) * toonStep(.62, h) * a * toonTune.y * (metal > .4 ? 1. : smoothstep(.85, .5, rough));
  if (metal > .4) { float y = reflect(-V, N).y; o *= mix(.45, .95, toonStep(-.05, y)); o += c * .5 * toonStep(.45, y) * (1. - toonStep(.68, y)); }
  o += (c * .38 + .022) * toonStep(.7, 1. - up) * toonStep(.05, d) * lit * toonTune.z;
  float m = min(o.r, min(o.g, o.b)); outgoingLight = (o + (m < .04 ? sqrt(max(0., m) / 6.25) - m : .04)) / ${exposure.toFixed(4)}; }
`;
// kinds of surface. shade, deep: what the colour is multiplied by in the first and second step of shade; round: how far the round head lights it; gleam, rim: strength of the highlight and of the bright edge; flat: how coarse a picture gets, in its own pixels; even: how far around a point (as a power of two) its colour is evened out, and which differences in brightness and in hue are left out
const COLD = {shade: [.62, .64, .7], deep: [.44, .47, .55]};      // skin without red in it (the undead) gets no red shade, and its dark eyes and stains stay visible
const KIND = {
  skin: {shade: [.84, .62, .58], deep: [.7, .47, .46], round: .62, gleam: 0, rim: .55, flat: 5, even: [7, .3, .3]},
  hair: {shade: [.6, .53, .62], deep: [.42, .36, .46], round: 0, gleam: .9, rim: .8, flat: 4, even: [5, .16, .3]},
  strands: {shade: [.6, .53, .62], deep: [.42, .36, .46], round: .7, gleam: 0, rim: .6, flat: 5, even: [5, .06, .3]},      // hair out of a picture
  cloth: {shade: [.62, .58, .7], deep: [.44, .41, .54], round: 0, gleam: .7, rim: .8, flat: 2.5, even: [4, .14, .08]},
  eye: {shade: [.8, .76, .84], deep: [.8, .76, .84], round: 0, gleam: 0, rim: 0, flat: 0},
  line: {shade: [1, 1, 1], deep: [1, 1, 1], round: 0, gleam: 0, rim: 0, flat: 0}};

export const celled = m => done.has(m);
// features: where the skin's picture holds brows and lips. '' everywhere, 'none' nowhere (hands), 'keep' by the attribute of that name (x and y as in toonFlat)
export const cel = (m, kind, exposure = 1, features = '') => { const k = KIND[kind], was = m.onBeforeCompile, key = m.customProgramCacheKey?.() ?? '';
  const u = {toonOn: on, toonCore: core, toonShade: {value: new THREE.Vector3(...k.shade)}, toonDeep: {value: new THREE.Vector3(...k.deep)}, toonTune: {value: new THREE.Vector4(k.round, k.gleam, k.rim, k.flat)}, toonEven: {value: new THREE.Vector3(...k.even || [0, 0, 0])}, toonMean: {value: new THREE.Vector4(0, 0, 0, 0)}};
  m.onBeforeCompile = function (q, r) { was.call(this, q, r); Object.assign(q.uniforms, u);
    const at = {'': 'vec2(0., 1.)', none: 'vec2(0.)', keep: 'vKeep'}[features]; if (features === 'keep') { q.vertexShader = 'attribute vec2 keep; varying vec2 vKeep;\n' + q.vertexShader.replace('#include <uv_vertex>', '#include <uv_vertex>\nvKeep = keep;'); q.fragmentShader = 'varying vec2 vKeep;\n' + q.fragmentShader; }
    q.fragmentShader = q.fragmentShader.replace('texture2D(pic, vPlace).rgb', 'toonFlat(pic, vPlace, texture2D(pic, vPlace).rgb, vKeep)').replace('diffuseColor.rgb = drawnOn.rgb;', 'diffuseColor.rgb = toonFlat(map, vMapUv, drawnOn.rgb, vec2(0., 1.));')
      .replace('#include <map_fragment>', `#include <map_fragment>\n#ifdef USE_MAP\nif (toonOn > .5) diffuseColor.rgb *= toonFlat(map, vMapUv, sampledDiffuseColor.rgb, ${at}) / max(sampledDiffuseColor.rgb, vec3(.002));\n#endif`)
      .replace('void main() {', HEAD + 'void main() {').replace('#include <opaque_fragment>', () => BODY(exposure) + '#include <opaque_fragment>'); };
  m.customProgramCacheKey = () => key + '|toon' + features; done.set(m, u); return m; };

// the one colour that a painted skin is evened out to: from the lighter part of what its picture shows at the points uv (pairs, 0..1, counted from the top left of the picture)
export const evenSkin = (m, image, uv) => { const n = 256, c = document.createElement('canvas'); c.width = c.height = n; const x = c.getContext('2d', {willReadFrequently: true}); x.drawImage(image, 0, 0, n, n); const d = x.getImageData(0, 0, n, n).data, all = [];
  for (let i = 0; i < uv.length; i += 2) { const j = (Math.min(n - 1, Math.floor(uv[i + 1] * n)) * n + Math.min(n - 1, Math.floor(uv[i] * n))) * 4; all.push([d[j] * .2126 + d[j + 1] * .7152 + d[j + 2] * .0722, d[j], d[j + 1], d[j + 2]]); }
  all.sort((a, b) => a[0] - b[0]); const some = all.slice(Math.floor(all.length * .75), Math.ceil(all.length * .95)), o = [1, 2, 3].map(k => some.reduce((s, q) => s + q[k], 0) / some.length / 255), t = new THREE.Color().setRGB(...o, THREE.SRGBColorSpace);
  const u = done.get(m), warm = Math.min(1, Math.max(0, (t.r / Math.max(t.g, .002) - 1.1) / .3)); u.toonMean.value.set(t.r, t.g, t.b, .92); u.toonEven.value.x = warm ? KIND.skin.even[0] : 0; u.toonTune.value.w = warm ? KIND.skin.flat : 9; for (const [k, v] of [['shade', u.toonShade], ['deep', u.toonDeep]]) v.value.fromArray(COLD[k]).lerp(new THREE.Vector3(...KIND.skin[k]), warm); };

// a line around a mesh: the same mesh again, inside out, a little larger on the screen, in a dark tone of its own colour
export const outline = (o, {px = 2.2, ink = .3, exposure = 1, back = 2} = {}) => { const s = o.material, m = new THREE.MeshLambertMaterial({side: THREE.BackSide, color: s.color, map: s.map, vertexColors: s.vertexColors, alphaTest: s.alphaTest ? .5 : 0}), w = {value: px};
  m.onBeforeCompile = q => { q.uniforms.toonView = view; q.uniforms.toonPx = w; q.vertexShader = 'uniform vec2 toonView; uniform float toonPx;\n' + q.vertexShader.replace('#include <project_vertex>', `#include <project_vertex>
vec3 off = -normalize(transformedNormal); gl_Position.xy += off.xy * toonPx * toonView.y / 900. * 2. / toonView * gl_Position.w; vec4 far = projectionMatrix * (mvPosition - vec4(0., 0., ${back.toFixed(5)}, 0.)); gl_Position.z = far.z / far.w * gl_Position.w;`);
    q.fragmentShader = q.fragmentShader.replace('#include <opaque_fragment>', `outgoingLight = (diffuseColor.rgb * vec3(${ink}, ${(ink * .8).toFixed(3)}, ${(ink * .85).toFixed(3)}) + .004) / ${exposure.toFixed(4)};\n#include <opaque_fragment>`); };
  const h = o.isSkinnedMesh ? new THREE.SkinnedMesh(o.geometry, m) : new THREE.Mesh(o.geometry, m); if (o.isSkinnedMesh) h.bind(o.skeleton, o.bindMatrix); if (o.morphTargetInfluences) { h.morphTargetInfluences = o.morphTargetInfluences; h.morphTargetDictionary = o.morphTargetDictionary; }
  m.customProgramCacheKey = () => `toon line ${ink} ${exposure} ${back}`; h.frustumCulled = false; h.visible = on.value > 0; h.raycast = () => {}; h.name = 'toon_line'; h.onBeforeRender = R => { R.getDrawingBufferSize(view.value); }; o.add(h); sets.push(h); return h; };
export const setToon = v => { on.value = v ? 1 : 0; for (const h of sets) h.visible = !!v; };
export const isToon = () => on.value > 0;
