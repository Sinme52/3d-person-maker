// node model/anime/pack_viewer.mjs figure.vrm out.html [skeleton.vrm] [name=figure.vrm[,skeleton.vrm] ...]     (skeleton.vrm: from bones.py; name=...: more figures to switch to, name= alone names the first one; needs: npm i three @pixiv/three-vrm esbuild)
import {readFileSync, writeFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {join} from 'node:path';
import {gzipSync} from 'node:zlib';
const [model, out, ...rest] = process.argv.slice(2), bones = rest.find(a => !a.includes('=')), more = rest.filter(a => a.includes('=')).map(a => { const [name, files] = a.split('='); return [name, ...files.split(',').filter(Boolean)]; }), own = more.find(m => m.length === 1), cast = [[own?.[0] ?? '1人目', model, ...(bones ? [bones] : [])], ...more.filter(m => m.length > 1)], pack = f => gzipSync(readFileSync(f), {level: 9}).toString('base64'), need = createRequire(join(process.cwd(), 'x.js')), {buildSync} = need('esbuild');
const js = buildSync({entryPoints: [fileURLToPath(new URL('viewer.js', import.meta.url))], bundle: true, minify: true, format: 'iife', write: false, legalComments: 'inline', nodePaths: [join(process.cwd(), 'node_modules')]}).outputFiles[0].text;
writeFileSync(out, `<!DOCTYPE html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>アニメ調キャラクター</title>
<meta name="claude:search" content="ブラウザで見るアニメ調の3Dキャラクター。回転と拡大、表情、目の動き、口の形、ポーズを切り替えられる3Dモデルビューア。">
<style>
body{margin:0;height:100dvh;display:flex;font:15px/1.6 system-ui,"Hiragino Sans","Noto Sans JP",sans-serif;color:#23262f;background:#f3f3f6}
#view{flex:1;min-width:0;min-height:0;position:relative}#view canvas{display:block;position:absolute;inset:0;touch-action:none}#wait{position:absolute;inset:0;display:grid;place-items:center}
aside{width:260px;box-sizing:border-box;padding:20px;overflow:auto}h1{font-size:18px;margin:0 0 4px}h2{font-size:13px;margin:18px 0 6px;color:#5b6070}p{margin:0;font-size:13px;color:#5b6070}
aside div{display:flex;flex-wrap:wrap;gap:6px}button{font:inherit;font-size:14px;min-height:36px;padding:4px 12px;border:1px solid #c5c8d2;border-radius:8px;background:#fff;color:inherit;cursor:pointer}button[aria-pressed=true]{background:#364159;border-color:#364159;color:#fff}button:focus-visible{outline:3px solid #e57f51;outline-offset:1px}
@media(max-width:720px){body{flex-direction:column}aside{width:auto;max-height:44dvh;padding:12px 16px}h2{margin:10px 0 4px}}
</style></head><body><main id="view"><span id="wait">読み込み中です…</span></main>
<aside><h1>アニメ調キャラクター</h1><p>ドラッグで回転、ホイールかピンチで拡大します。</p>${cast.length > 1 ? '<h2>キャラクター</h2><div id="cast"></div>' : ''}<h2>表情</h2><div id="faces"></div><h2>目</h2><div id="gazes"></div><h2>口の形</h2><div id="talk"></div><h2>ポーズ</h2><div id="poses"></div>${bones ? '<h2>中を見る</h2><div id="inside"></div>' : ''}<h2>見る位置</h2><div id="camera"></div>${bones ? '<p style="margin-top:18px;font-size:12px">骨と首の筋肉：BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International（このキャラクターに合わせて変形）</p>' : ''}</aside>
${cast.map(([name, f, b]) => `<script type="text/plain" class="figure" data-name="${name}">${pack(f)}</script>` + (b ? `<script type="text/plain" class="skeleton">${pack(b)}</script>` : '')).join('')}<script>${js.replaceAll('</script', '<\\/script')}</script></body></html>`);
