// Speech: the shapes of the mouth, the sounds made of them, and how a line of text becomes a row of sounds.
// Nothing here knows the page, so the editor, face.mjs and tests read the same file.
//
//   SHAPES  a shape is a set of contractions (the sliders of 表情), like the expressions. To change or add one, edit it here.
//   KANA    Japanese: every kana is its vowel; M, B and P close the lips first, W rounds them.
//   GROUPS  English: the 42 sounds of phonics in the usual seven groups. Sounds that look alike on the lips share a shape.

export const SHAPES = {
  A: ['あ', {x_jaw: 58, x_lev: 8}],
  I: ['い', {x_jaw: 9, x_riso: 62, x_dli: 38, x_lev: 14}],
  U: ['う', {x_jaw: 16, x_oor: 66, x_cover: 75}],
  E: ['え', {x_jaw: 32, x_riso: 42, x_dli: 12, x_lev: 8}],
  O: ['お', {x_jaw: 42, x_oor: 72, x_cover: 45}],
  NN: ['ん', {x_jaw: 3, x_ment: 12}],
  AE: ['a (cat)', {x_jaw: 48, x_riso: 48, x_lev: 14}],
  IH: ['i (sit)', {x_jaw: 17, x_riso: 34, x_dli: 18, x_lev: 6}],
  OH: ['o (dog)', {x_jaw: 54, x_oor: 38, x_cover: 20}],
  UH: ['u (cup)', {x_jaw: 34, x_lev: 5}],
  OO: ['oo (moon), w', {x_jaw: 19, x_oor: 88, x_cover: 95}],
  UU: ['oo (book)', {x_jaw: 21, x_oor: 76, x_cover: 65}],
  ER: ['er (her)', {x_jaw: 20, x_oor: 40, x_dli: 15}],
  M: ['m, b, p', {x_press: 100}],
  F: ['f, v', {x_jaw: 12, x_tuck: 100}],
  TH: ['th', {x_jaw: 22, x_tout: 100, x_riso: 10}],
  T: ['t, d, n', {x_jaw: 17, x_tip: 100, x_riso: 12}],
  L: ['l', {x_jaw: 29, x_tip: 100}],
  K: ['k, g, ng', {x_jaw: 22, x_tback: 100}],
  S: ['s, z', {x_riso: 42, x_dli: 42, x_lev: 18}],
  SH: ['sh, ch, j', {x_jaw: 3, x_oor: 68, x_dli: 45, x_lev: 34}],
  R: ['r', {x_jaw: 15, x_oor: 60, x_dli: 18, x_cover: 35, x_tback: 45}],
};
export const SLIDERS = [...new Set(Object.values(SHAPES).flatMap(s => Object.keys(s[1])))];
// what stays of the face's own expression while it speaks; the rest of these sliders belongs to the speech
const STAYS = {x_riso: .35, x_lev: .35, x_ment: .35};

// The expressions that go out with a finished model, under the names VRM uses. They lie on top of the mouth shapes and the blink there, one simply added to the other,
// so they open the jaw and close the lids less than the types of the editor do.
export const FEELINGS = {
  happy: ['喜び', {x_zyg: 80, x_ooc: 28, x_riso: 22, x_lev: 14}],
  angry: ['怒り', {x_corr: 95, x_lift: 22, x_ooc: 12, x_nas: 60, x_mass: 70, x_dao: 34, x_ment: 28, x_press: 20}],
  sad: ['悲しみ', {x_front_in: 100, x_corr: 22, x_dao: 80, x_ment: 45, x_lid: 16}],
  relaxed: ['楽しみ', {x_zyg: 42, x_ooc: 14, x_lid: 12, x_riso: 12, x_front_out: 14}],
  surprised: ['驚き', {x_front_in: 95, x_front_out: 95, x_lift: 95, x_jaw: 24, x_oor: 18}],
};

// ---- Japanese
const ROWS = {A: 'あかがさざただなはばぱまやらわぁゃゎ', I: 'いきぎしじちぢにひびぴみりぃゐ', U: 'うくぐすずつづぬふぶぷむゆるぅゅゔ', E: 'えけげせぜてでねへべぺめれぇゑ', O: 'おこごそぞとどのほぼぽもよろをぉょ'};
export const KANA = Object.fromEntries(Object.entries(ROWS).flatMap(([v, l]) => [...l].map(k => [k, ['ばぱまびぴみぶぷむべぺめぼぽも'.includes(k) ? 'M' : 'わゎ'.includes(k) ? 'U' : null, v].filter(Boolean)])));
const SMALL = 'ぁぃぅぇぉゃゅょゎ', BEAT = 150;              // ms of one beat (haku)
const kana = s => { const out = [], put = (shape, ms, text) => out.push({shape, ms, text}); s = [...s];
  s.forEach((k, i) => { const last = out.at(-1), next = KANA[s[i + 1]];
    if (k === 'ー') { if (last) { last.ms += BEAT; last.text += k; } return; }
    if (k === 'っ') return put(next?.[0] === 'M' ? 'M' : last?.shape ?? 'NN', BEAT * .8, k);
    if (k === 'ん') return put(next?.[0] === 'M' ? 'M' : 'NN', BEAT, k);
    if (SMALL.includes(k) && last) { const v = KANA[k].at(-1), full = last.ms; last.ms = full * .3; return put(v, full * .7, k); }      // きゃ: a glimpse of i, then a
    if (k === 'う' && last?.shape === 'O') return put('O', BEAT, k);                       // こう is a long o
    const [a, b] = KANA[k]; if (b) { put(a, BEAT * .4, k); put(b, BEAT * .75, ''); } else put(a, BEAT, k); }); return out; };

// ---- English: [letters, example, shapes with their share of the time]
const C = 90, V = 170, W = 260;                            // ms: consonant, vowel, gliding vowel
export const GROUPS = [
  [['s', 'sun', 'S', C], ['a', 'cat', 'AE', V], ['t', 'top', 'T', C], ['i', 'sit', 'IH', V], ['p', 'pig', 'M', C], ['n', 'net', 'T', C]],
  [['ck', 'kick', 'K', C], ['e', 'bed', 'E', V], ['h', 'hat', '', 50], ['r', 'red', 'R', C], ['m', 'map', 'M', C], ['d', 'dog', 'T', C]],
  [['g', 'go', 'K', C], ['o', 'dog', 'OH', V], ['u', 'cup', 'UH', V], ['l', 'leg', 'L', C], ['f', 'fish', 'F', C], ['b', 'bus', 'M', C]],
  [['ai', 'rain', 'E I', W], ['j', 'jam', 'SH', C], ['oa', 'boat', 'O OO', W], ['ie', 'pie', 'A I', W], ['ee', 'tree', 'I', V], ['or', 'fork', 'O', V]],
  [['z', 'zoo', 'S', C], ['w', 'win', 'OO', C], ['ng', 'ring', 'K', C], ['v', 'van', 'F', C], ['oo', 'book', 'UU', V], ['OO', 'moon', 'OO', V]],
  [['y', 'yes', 'I', 70], ['x', 'box', 'K S', 150], ['ch', 'chip', 'SH', C], ['sh', 'ship', 'SH', C], ['th', 'this', 'TH', 110], ['TH', 'thin', 'TH', 110]],
  [['qu', 'queen', 'K OO', 150], ['ou', 'out', 'A OO', W], ['oi', 'coin', 'O I', W], ['ue', 'cue', 'I OO', W], ['er', 'her', 'ER', V], ['ar', 'car', 'A', V]],
];
const SOUND = Object.fromEntries(GROUPS.flat().map(s => [s[0], s]));
// one sound as steps; a gliding vowel spends more time on its first half
export const sound = (id, text = id.toLowerCase()) => { const [, , l, ms] = SOUND[id], q = l.split(' ').filter(Boolean); return q.map((shape, i) => ({shape, ms: ms * (q.length < 2 ? 1 : i ? .42 : .58), text: i ? '' : text})); };
// words that break the rules, as sounds
const ODD = Object.fromEntries('the th u|a u|i ie|to t OO|do d OO|you y OO|who h OO|two t OO|is i z|his h i z|as a z|has h a z|was w o z|of o v|one w u n|once w u n s|said s e d|says s e z|are ar|were w er|have h a v|give g i v|live l i v|love l u v|some s u m|come ck u m|done d u n|does d u z|what w o t|your y or|they th ai|their th e r|there th e r|where w e r|people p ee p l|hello h e l oa|thank TH a ng ck|think TH i ng ck|thing TH i ng|three TH r ee|world w er l d|word w er d|work w er ck|good g oo d|look l oo ck|book b oo ck|put p oo t|could ck oo d|would w oo d|should sh oo d|friend f r e n d|great g r ai t|know n oa|show sh oa|low l oa|very v e r ee|any e n ee|many m e n ee|eye ie|goodbye g oo d b ie|today t u d ai|im ie m|ive ie v|youre y or|dont d oa n t|wont w oa n t|cant ck ar n t|whats w o t s|theyre th e r'.split('|').map(w => { const [k, ...s] = w.split(' '); return [k, s]; }));
// spelling, longest first: [letters, sounds, condition on what follows, on what comes before]
const vow = 'aeiouy', RULES = [
  ['tch', 'ch'], ['dge', 'j'], ['igh', 'ie'], ['ear', 'ee r'], ['air', 'e r'], ['are', 'e r', /^$/], ['ire', 'ie er', /^$/], ['ore', 'or'], ['our', 'or'], ['ure', 'ue er', /^$/], ['tion', 'sh u n'], ['sion', 'sh u n'], ['ous', 'u s', /^$/],
  ['ing', 'i ng', /^(s?)$/], ['ck', 'ck'], ['ch', 'ch'], ['sh', 'sh'], ['th', 'TH'], ['ph', 'f'], ['wh', 'w'], ['wr', 'r', null, /^$/], ['kn', 'n', null, /^$/], ['mb', 'm', /^$/], ['qu', 'qu'], ['ng', 'ng'], ['nk', 'ng ck'],
  ['ai', 'ai'], ['ay', 'ai'], ['ea', 'ee'], ['ee', 'ee'], ['ey', 'ee'], ['ei', 'ai'], ['ie', 'ie', /^[sd]?$/], ['ie', 'ee'], ['oa', 'oa'], ['oe', 'oa', /^s?$/], ['ow', 'ou'], ['ou', 'ou'], ['oi', 'oi'], ['oy', 'oi'], ['oo', 'OO'], ['ue', 'ue'], ['ew', 'ue'], ['ui', 'OO'], ['au', 'or'], ['aw', 'or'], ['al', 'or', /^[lk]/],
  ['ar', 'ar', /^([^aeiouy]|$)/], ['or', 'or', /^([^aeiouy]|$)/], ['er', 'er', /^([^aeiouy]|$)/], ['ir', 'er', /^([^aeiouy]|$)/], ['ur', 'er', /^([^aeiouy]|$)/],
  ['a', 'ai', /^[^aeiouywxr]e([sd]?)$/], ['e', 'ee', /^[^aeiouywxr]e$/], ['i', 'ie', /^[^aeiouywxr]e([sd]?)$/], ['o', 'oa', /^[^aeiouywxr]e([sd]?)$/], ['u', 'ue', /^[^aeiouywxr]e([sd]?)$/],      // magic e
  ['e', 'ee', /^$/, /^[^aeiouy]+$/], ['o', 'oa', /^$/], ['y', 'ie', /^$/, /^[^aeiouy]+$/], ['y', 'ee', /^$/], ['y', 'y', /^[aeiou]/], ['y', 'i'],
  ['e', '', /^$/, /[aeiouy]/], ['es', 's', /^$/, /[aeiouy][^aeiouy]+$/], ['ed', 'd', /^$/, /[aeiouy][^aeiouytd]+$/], ['c', 's', /^[eiy]/], ['c', 'ck'], ['k', 'ck'], ['g', 'j', /^[ey]/], ['q', 'ck'],
  ...'a e i o u s t p n h r m d l f b j z w v x g'.split(' ').map(k => [k, k]),
];
export const spell = word => { const w = word.toLowerCase(); if (Object.hasOwn(ODD, w)) return ODD[w].map((s, i) => [s, i ? '' : w]); const out = [];
  for (let i = 0; i < w.length;) { const c = w[i]; if (c === w[i + 1] && !vow.includes(c)) { i++; continue; }              // a doubled consonant is one sound
    const r = RULES.find(([k, , after, before]) => w.startsWith(k, i) && (!after || after.test(w.slice(i + k.length))) && (!before || before.test(w.slice(0, i)))); if (!r) { i++; continue; }
    if (r[1]) r[1].split(' ').forEach((s, j) => out.push([s, j ? '' : r[0]])); i += r[0].length; } return out; };

// ---- a line of text: {steps: [{shape, ms, text}], unread: characters nobody can read here}; shape null is the face at rest
export const read = line => { const steps = [], unread = new Set(), s = line.normalize('NFKC').replace(/[ァ-ヶ]/g, k => String.fromCharCode(k.charCodeAt(0) - 0x60)).replace(/[’`]/g, "'").replace(/[〜~]/g, 'ー');
  for (const [w] of s.matchAll(/[ぁ-ゖー]+|[a-z']+|[\s\S]/giu)) {
    if (/^[ぁ-ゖー]/.test(w)) { const l = [...w].filter(k => KANA[k] || 'んっー'.includes(k) || (unread.add(k), false)); steps.push(...kana(l)); }
    else if (/^[a-z]/i.test(w)) { steps.push(...spell(w.replaceAll("'", '')).flatMap(([k, t]) => sound(k, t))); }
    else if (/[、,;:・]/.test(w)) steps.push({shape: null, ms: 260, text: w}); else if (/[。.!?！？\n…]/.test(w)) steps.push({shape: null, ms: 420, text: w}); else if (/[\p{L}\p{N}]/u.test(w)) unread.add(w); }
  while (steps.length && !steps.at(-1).shape) steps.pop();
  return {steps, unread: [...unread]}; };

// ---- steps in time. A shape is held for the middle of its step and flows into the next one.
export const timed = (steps, slow = 1) => { let t = 160; const keys = [{t: 0, shape: null, text: ''}]; for (const {shape, ms, text} of steps) { const d = ms * slow, rim = Math.min(.36 * d, 75 * slow); keys.push({t: t + rim, shape, text}, {t: t + d - rim, shape, text}); t += d; } keys.push({t: t + 200, shape: null, text: ''}); return {keys, ms: t + 200}; };
// shares of the shapes at a time: [[shape or null, share], …]
export const mix = ({keys}, t) => { let i = keys.findIndex(k => k.t > t); if (i < 0) return [[null, 1]]; if (!i) i = 1; const a = keys[i - 1], b = keys[i], u = Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t || 1))), w = u * u * (3 - 2 * u); return a.shape === b.shape ? [[a.shape, 1]] : [[a.shape, 1 - w], [b.shape, w]]; };
export const said = ({keys}, t) => keys.findLast(k => k.t <= t && k.text)?.text ?? '';
// slider values of such a mix over the face's own values
export const blend = (shares, own) => Object.fromEntries(SLIDERS.map(k => [k, Math.min(100, shares.reduce((n, [s, w]) => n + w * (s ? (SHAPES[s][1][k] || 0) + (STAYS[k] || 0) * (own[k] || 0) : own[k] || 0), 0))]));
