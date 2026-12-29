"""Faces in a drawing and 28 points on each, found by two published networks (both MIT licence, fetched on first use, 83 MB):
the face finder of deepghs/anime_face_detection and the landmarks of hysts/anime-face-detector-hrnetv2, here run without PyTorch.

  faces(picture) -> [(left, top, right, bottom, score)]      points(picture, face) -> 28 x (x, y, score)
"""
import json, os, struct, sys, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image

HOME = Path(os.environ.get('ANIME_FACE_MODELS', Path.home() / '.cache' / 'anime-face'))
HUB = 'https://huggingface.co/'
FINDER = HUB + 'deepghs/anime_face_detection/resolve/main/face_detect_v1.4_s/model.onnx'
MARKS = HUB + 'hysts/anime-face-detector-hrnetv2/resolve/main/model.safetensors'
# what the 28 points are, left and right as seen in the picture
JAW, BROWS, EYES, NOSE, MOUTH = [0, 1, 2, 3, 4], ([5, 6, 7], [8, 9, 10]), ([11, 12, 13, 14, 15, 16], [17, 18, 19, 20, 21, 22]), 23, [24, 25, 26, 27]
PAIRS = [(0, 4), (1, 3), (5, 10), (6, 9), (7, 8), (11, 19), (12, 18), (13, 17), (14, 22), (15, 21), (16, 20), (24, 26)]
_open = {}


def _fetch(url, name):
    p = HOME / name
    if not p.exists():
        HOME.mkdir(parents=True, exist_ok=True); part = p.with_name(name + '.part'); print('fetching', url, file=sys.stderr); urllib.request.urlretrieve(url, part); part.replace(p)
    return p


def _session(name):
    if name not in _open:
        import onnxruntime as ort
        if name == 'finder': p = _fetch(FINDER, 'finder.onnx')
        else:
            p = HOME / 'landmarks.onnx'
            if not p.exists(): convert(_fetch(MARKS, 'landmarks.safetensors'), p)
        o = ort.SessionOptions(); o.intra_op_num_threads = int(os.environ.get('OMP_NUM_THREADS', 0)); _open[name] = ort.InferenceSession(str(p), o, providers=['CPUExecutionProvider'])
    return _open[name]


def faces(im, least=.3):
    """Boxes of the faces, the surest first."""
    im = im.convert('RGB'); k = min(1280 / max(im.size), 2.); w, h = [max(32, round(v * k / 32) * 32) for v in im.size]; x = np.asarray(im.resize((w, h), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
    y = _session('finder').run(None, {_session('finder').get_inputs()[0].name: x})[0][0].T; y = y[y[:, 4] > least]; y = y[np.argsort(-y[:, 4])]
    b = np.stack([y[:, 0] - y[:, 2] / 2, y[:, 1] - y[:, 3] / 2, y[:, 0] + y[:, 2] / 2, y[:, 1] + y[:, 3] / 2], -1) * [im.width / w, im.height / h, im.width / w, im.height / h]; keep = []
    for i in range(len(b)):
        a = b[i]; same = lambda c: max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1])) > .3 * min((a[2] - a[0]) * (a[3] - a[1]), (c[2] - c[0]) * (c[3] - c[1]))
        if not any(same(b[j]) for j in keep): keep.append(i)
    return [(*map(float, b[i]), float(y[i, 4])) for i in keep]


def _look(im, crops):
    """Points for square crops (left, top, side), each seen as it is and mirrored."""
    im = im.convert('RGB'); C = []
    for a, b, s in crops:
        k = max(1, s / 512); q = im if k == 1 else im.reduce(int(k)); d = im.width / q.width; c = np.asarray(q.transform((256, 256), Image.AFFINE, (s / 256 / d, 0, a / d, 0, s / 256 / d, b / d), Image.BICUBIC, fillcolor=im.getpixel((2, 2))), np.float32)
        c = ((c / 255 - [.485, .456, .406]) / [.229, .224, .225]).astype(np.float32).transpose(2, 0, 1); C += [c, c[:, :, ::-1]]
    M = _session('marks').run(None, {'image': np.stack(C)})[0]; swap = np.arange(28); out = []
    for i, j in PAIRS: swap[i], swap[j] = j, i
    for i, (a, b, s) in enumerate(crops):
        f = M[2 * i + 1][swap][:, :, ::-1]; m = (M[2 * i] + np.concatenate([f[:, :, :1], f[:, :, :-1]], 2)) / 2
        for n in range(28):
            v, u = np.unravel_index(m[n].argmax(), (64, 64)); v0, v1, u0, u1 = max(v - 2, 0), min(v + 3, 64), max(u - 2, 0), min(u + 3, 64); q = np.maximum(m[n, v0:v1, u0:u1], 0) ** 2; q = q / q.sum(); yy, xx = np.mgrid[v0:v1, u0:u1]
            out.append((a + (q * xx).sum() * s / 64, b + (q * yy).sum() * s / 64, m[n].max()))
    return np.array(out).reshape(-1, 28, 3)


def points(im, face, sizes=(.85, 1.05, 1.3, 1.6, 2., 2.5)):
    """28 points (x, y, how sure 0..1). The crop is chosen by how sure the network is of all of them, then a few crops like it are averaged."""
    x0, y0, x1, y1 = face[:4]; side = max(x1 - x0, y1 - y0); mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    for _ in range(2):
        P = _look(im, [(*(mid + [0, d * side] - side * k / 2), side * k) for k in sizes for d in ((-.08, .12) if _ == 0 else (0,))]); sure = np.clip(P[:, :, 2], 0, 1); best = (np.sort(sure, 1)[:, :7].mean(1) + sure.mean(1)).argmax(); p = P[best]
        good = p[p[:, 2] > .3]; good = p if len(good) < 12 else good; mid = (good[:, :2].min(0) + good[:, :2].max(0)) / 2; side = max(np.ptp(good[:, :2], axis=0)); sizes = (1.2, 1.35, 1.5, 1.7)
    order = np.argsort(-(np.sort(sure, 1)[:, :7].mean(1) + sure.mean(1)))[:3]; w = np.maximum(P[order][:, :, 2:], .01) ** 2; return np.concatenate([(P[order][:, :, :2] * w).sum(0) / w.sum(0), P[order][:, :, 2:].mean(0)], -1)


def tensors(path):
    b = open(path, 'rb').read(); n = struct.unpack('<Q', b[:8])[0]; head = json.loads(b[8:8 + n]); head.pop('__metadata__', None); kind = {'F32': '<f4', 'I64': '<i8'}
    return {k: np.frombuffer(b, kind[v['dtype']], offset=8 + n + v['data_offsets'][0], count=int(np.prod(v['shape'], dtype=int))).reshape(v['shape']) for k, v in head.items()}


def convert(source, out):
    """The landmark weights as an ONNX graph (HRNetV2-W18 with a head that draws one map for each point)."""
    from onnx import TensorProto as T, helper as h, numpy_helper as nh, save, checker
    W = tensors(source); nodes, init = [], {}; count = [0]

    def op(kind, x, **a):
        count[0] += 1; o = f't{count[0]}'; nodes.append(h.make_node(kind, x if isinstance(x, list) else [x], [o], **a)); return o

    def put(k, v=None): init[k] = nh.from_array(np.array(W[k] if v is None else v), k); return k
    def conv(x, k, s=1):
        w = W[k + '.weight']; p = w.shape[2] // 2; return op('Conv', [x, put(k + '.weight')] + ([put(k + '.bias')] if k + '.bias' in W else []), kernel_shape=list(w.shape[2:]), strides=[s, s], pads=[p] * 4)
    norm = lambda x, k: op('BatchNormalization', [x] + [put(f'{k}.{n}') for n in ('weight', 'bias', 'running_mean', 'running_var')], epsilon=1e-5)
    relu = lambda x: op('Relu', x); add = lambda a, b: op('Add', [a, b])
    def grow(x, k): return op('Resize', [x, '', put(f'scale{k}', np.array([1, 1, k, k], np.float32))], mode='linear', coordinate_transformation_mode='half_pixel')

    def block(x, k, deep=False):
        y = x; n = 3 if deep else 2
        for i in range(1, n + 1):
            y = norm(conv(y, f'{k}.conv{i}'), f'{k}.bn{i}'); y = relu(y) if i < n else y
        return relu(add(y, norm(conv(x, k + '.downsample.0'), k + '.downsample.1') if k + '.downsample.0.weight' in W else x))
    B = 'backbone.'; x = 'image'
    for i in (1, 2): x = relu(norm(conv(x, f'{B}conv{i}', 2), f'{B}bn{i}'))
    for i in range(4): x = block(x, f'{B}layer1.{i}', True)
    X = [x]
    for stage, modules in ((2, 1), (3, 4), (4, 3)):
        t = f'{B}transition{stage - 1}.'; new = []
        for i in range(stage):
            if f'{t}{i}.0.weight' in W: new.append(relu(norm(conv(X[min(i, len(X) - 1)], f'{t}{i}.0'), f'{t}{i}.1')))
            elif f'{t}{i}.0.0.weight' in W: new.append(relu(norm(conv(X[-1], f'{t}{i}.0.0', 2), f'{t}{i}.0.1')))
            else: new.append(X[i])
        X = new
        for m in range(modules):
            k = f'{B}stage{stage}.{m}.'
            for i in range(stage):
                for b in range(4): X[i] = block(X[i], f'{k}branches.{i}.{b}')
            Y = []
            for i in range(stage):
                y = None
                for j in range(stage):
                    z = X[j]; f = f'{k}fuse_layers.{i}.{j}'
                    if j > i: z = grow(norm(conv(z, f + '.0'), f + '.1'), 2 ** (j - i))
                    for s in range(i - j): z = norm(conv(z, f'{f}.{s}.0', 2), f'{f}.{s}.1'); z = relu(z) if s < i - j - 1 else z
                    y = z if y is None else add(y, z)
                Y.append(relu(y))
            X = Y
    H = 'keypoint_head.final_layer.'; x = op('Concat', [X[0]] + [grow(v, 2 ** i) for i, v in enumerate(X) if i], axis=1); x = conv(relu(norm(conv(x, H + '0'), H + '1')), H + '3')
    nodes[-1].output[0] = 'maps'; used = set(init); left = [k for k in W if k not in used and 'num_batches' not in k]; assert not left, left[:5]
    g = h.make_graph(nodes, 'landmarks', [h.make_tensor_value_info('image', T.FLOAT, ['n', 3, 256, 256])], [h.make_tensor_value_info('maps', T.FLOAT, ['n', 28, 64, 64])], list(init.values()))
    m = h.make_model(g, opset_imports=[h.make_opsetid('', 17)]); m.ir_version = 9; checker.check_model(m); save(m, str(out))
