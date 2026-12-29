"""Oracle upper-bound runner for SAM2-family trackers.

DIAGNOSTIC ONLY. This runner reads future ground truth ON PURPOSE, so its
numbers are upper bounds for method design, never benchmark results.

Modes
  zoom_tight     every frame is cropped around the GT box (side = max(256,
                 4*sqrt(w*h))) and resized to 1024x1024: perfect search region
                 plus magnification.
  zoom_centered  same GT-centred crop but side = max(W, H): perfect centring
                 without magnification. tight - centered isolates the
                 resolution effect.
  reinit         normal full-frame tracking; once IoU < 0.1 for 10 consecutive
                 GT-visible frames, the tracker is rebuilt and re-initialised
                 from the GT box of the next frame: perfect recovery.

The model code paths are the unchanged generators in runner.py (the same
wrapper used for the archived baseline runs).
"""
from __future__ import annotations

import argparse, json, math, random, shutil, socket, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

import runner as R
from mask_io import encode_mask

MODES = ('zoom_tight', 'zoom_centered', 'reinit')
MODELS = ('SAM2.1', 'SENTRY-D4S')
CROP_SIZE = 1024
TIGHT_CONTEXT = 4.0
TIGHT_MIN_SIDE = 256
FAIL_IOU = 0.1
FAIL_WINDOW = 10
MAX_RESETS = 150


# ---------------------------------------------------------------- geometry
def gt_boxes(meta):
    """Per-frame GT xywh, or None where the target is absent/invalid."""
    n = meta['frame_count']
    absent = meta.get('author_absent')
    out = []
    for i, b in enumerate(meta['groundtruth_xywh']):
        ok = b is not None and all(v is not None and math.isfinite(v) for v in b) and b[2] > 0 and b[3] > 0
        if absent is not None:
            ok = ok and not absent[i]
        else:
            ok = ok and bool(meta.get('visible', [True] * n)[i])
        out.append([float(v) for v in b] if ok else None)
    assert len(out) == n and out[0] is not None
    return out


def carried(gt):
    """GT for crop placement: carry the last visible box through absences."""
    last, out = gt[0], []
    for b in gt:
        last = b if b is not None else last
        out.append(last)
    return out


def crop_window(box, width, height, mode):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    if mode == 'zoom_tight':
        side = max(TIGHT_MIN_SIDE, TIGHT_CONTEXT * math.sqrt(w * h), 1.25 * max(w, h))
    elif mode == 'zoom_centered':
        side = max(width, height)
    else:
        raise ValueError(mode)
    side = int(math.ceil(side))
    return int(math.floor(cx - side / 2)), int(math.floor(cy - side / 2)), side


def to_crop(box, win):
    x0, y0, s = win
    f = CROP_SIZE / s
    x, y, w, h = box
    return [(x - x0) * f, (y - y0) * f, w * f, h * f]


def from_crop(box, win):
    x0, y0, s = win
    if box[2] <= 0 or box[3] <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    f = CROP_SIZE / s
    x, y, w, h = box
    return [x0 + x / f, y0 + y / f, w / f, h / f]


def box_iou(a, b):
    if a is None or b is None or a[2] <= 0 or a[3] <= 0:
        return 0.0
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter > 0 else 0.0


def write_crops(paths, boxes, mode, dest):
    dest.mkdir()
    out, windows = [], []
    for i, (p, b) in enumerate(zip(paths, boxes)):
        with Image.open(p) as im:
            im = im.convert('RGB')
            win = crop_window(b, im.width, im.height, mode)
            x0, y0, s = win
            crop = im.crop((x0, y0, x0 + s, y0 + s)).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR)
        target = dest / f'{i + 1:08d}.jpg'
        crop.save(target, quality=95)
        out.append(target)
        windows.append(win)
    return out, windows


# ------------------------------------------------------------ model access
def frames_iter(model, paths, box, checkpoint, out, report, dataset):
    """The unchanged runner.py generators: yields (idx, mask)."""
    if model == 'SAM2.1':
        gen = R.video_masks(model, paths, box, checkpoint, out, report, dataset)
    else:
        gen = R.sentry_masks(paths, box, checkpoint, out, report, dataset)
    for i, mask, _ in gen:
        yield i, (np.asarray(mask) > 0).astype(np.uint8)


def release(out):
    for d in ['dataset', 'DAM4SAM-runtime', 'loader-check', 'first-frame', 'crops']:
        if (out / d).exists():
            shutil.rmtree(out / d)


# ------------------------------------------------------------------ modes
def run_zoom(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    place = carried(gt)
    crops, windows = write_crops(paths, place, mode, out / 'crops')
    report['stage'] = 'crops_written'
    init = to_crop(gt[0], windows[0])
    boxes = []
    (out / 'model').mkdir()
    for i, mask in frames_iter(model, crops, init, checkpoint, out / 'model', report, dataset):
        assert i == len(boxes)
        b = from_crop(R.mask_box(mask, True), windows[i])
        boxes.append(gt[0] if i == 0 else b)
        native.write(json.dumps({'frame': i + 1, 'window_xys': windows[i], 'mask_pixels_in_crop': int(mask.sum())}) + '\n')
        report['frames_tracked'] = i + 1
    return boxes, {'windows_saved': 'oracle-frames.jsonl', 'crop_size': CROP_SIZE,
                   'tight_context': TIGHT_CONTEXT, 'tight_min_side': TIGHT_MIN_SIDE}


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_reinit(model, paths, gt, checkpoint, out, report, dataset, native):
    n = len(paths)
    boxes = [None] * n
    resets, t, seg = [], 0, 0
    while t < n:
        while t < n and gt[t] is None:  # wait for a visible GT box to re-initialise from
            boxes[t] = [0.0, 0.0, 0.0, 0.0]
            native.write(json.dumps({'frame': t + 1, 'segment': None, 'mask': 'm0,0,0,0,0'}) + '\n')
            t += 1
        if t >= n:
            break
        seg_dir = out / f'segment-{seg:03d}'
        seg_dir.mkdir()
        bad, next_t = 0, n
        allow_reset = len(resets) < MAX_RESETS
        gen = frames_iter(model, paths[t:], gt[t], checkpoint, seg_dir, report, dataset)
        try:
            for j, mask in gen:
                i = t + j
                b = R.mask_box(mask, True)
                # Global frame 0 is set to GT by the evaluator; at a reset frame we
                # keep the model's own prompted mask, not the GT box.
                boxes[i] = gt[0] if i == 0 else [float(v) for v in b]
                native.write(json.dumps({'frame': i + 1, 'segment': seg, 'mask': encode_mask(mask)}) + '\n')
                report['frames_tracked'] = i + 1
                if j > 0 and gt[i] is not None:
                    bad = bad + 1 if box_iou(boxes[i], gt[i]) < FAIL_IOU else 0
                if allow_reset and bad >= FAIL_WINDOW and i + 1 < n:
                    next_t = i + 1
                    break
        finally:
            gen.close()
            release(seg_dir)
            free_gpu()
        if next_t < n:
            resets.append({'detected_at_frame': next_t, 'segment_started_at_frame': t + 1})
        t, seg = next_t, seg + 1
    assert all(b is not None for b in boxes)
    return boxes, {'resets': resets, 'reset_count': len(resets), 'fail_iou': FAIL_IOU,
                   'fail_window': FAIL_WINDOW, 'max_resets': MAX_RESETS,
                   'reset_frame_output': 'model mask from GT-box prompt (not the GT box itself)'}


# ------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    meta = json.loads(a.metadata.read_text())
    R.validate_manifest(manifest)
    assert meta['key'] == manifest['key'] and meta['frame_count'] == manifest['frame_count']
    out = a.output.resolve()
    out.mkdir(exist_ok=False)
    report = {'status': 'running', 'stage': 'validating_inputs', 'ORACLE_FUTURE_GT_USED': True,
              'not_a_benchmark_result': True, 'model': a.model, 'mode': a.mode, 'key': manifest['key'],
              'dataset': manifest['dataset'], 'frame_count': manifest['frame_count'], 'frames_tracked': 0,
              'started_at_utc': datetime.now(timezone.utc).isoformat(), 'hostname': socket.gethostname()}
    t0 = time.monotonic()
    R.save(out / 'verification.json', report)
    try:
        package = Path(manifest['package']['path']).resolve()
        checkpoint = Path(manifest.get('checkpoint', {}).get('path', 'sam2.1_hiera_large.pt')).resolve()
        assert R.sha(package) == manifest['package']['sha256']
        assert R.sha(checkpoint) == R.CHECKPOINT_SHA
        R.unpack(package, out / 'dataset')
        paths = [(out / 'dataset' / n).resolve() for n in manifest['frames']]
        assert all(q.is_file() for q in paths)
        gt = gt_boxes(meta)
        import torch, torchvision
        assert torch.cuda.is_available()
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        report['runtime'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
                             'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0)}
        R.verify_baseline_sources(report)
        report.update(stage='cuda_ready', oracle_runner_sha256=R.sha(Path(__file__)),
                      runner_sha256=R.sha(Path(R.__file__)), package_sha256=manifest['package']['sha256'])
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16), \
                (out / 'oracle-frames.jsonl').open('x') as native:
            if a.mode == 'reinit':
                boxes, details = run_reinit(a.model, paths, gt, checkpoint, out, report, manifest['dataset'], native)
            else:
                boxes, details = run_zoom(a.model, paths, gt, a.mode, checkpoint, out, report, manifest['dataset'], native)
        assert len(boxes) == manifest['frame_count']
        with (out / 'boxes.txt').open('x') as f:
            for b in boxes:
                f.write(','.join(f'{float(v):.8f}' for v in b) + '\n')
        report.update(status='verified', stage='complete', oracle=details, boxes_sha256=R.sha(out / 'boxes.txt'))
    except BaseException as error:
        report.update(status='failed', error=repr(error), traceback=traceback.format_exc())
        print(report['traceback'], flush=True)
    finally:
        release(out)
        for d in out.glob('model'):
            release(d)
        report.update(elapsed_seconds=time.monotonic() - t0, finished_at_utc=datetime.now(timezone.utc).isoformat())
        R.save(out / 'verification.json', report)
    return 0 if report['status'] == 'verified' else 1


if __name__ == '__main__':
    sys.exit(main())
