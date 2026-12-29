#!/usr/bin/env python3
"""Shrink the result of one mb_runner.py run (mode mb_v1 / mb_v1e) to what the arbiter's training reads, as ONE file slim.npz.
Meant to run on the machine that produced the result, right after each sequence, so that less has to be sent back.
Needs only numpy and scipy (both are in DAM4SAM's requirements.txt). It reads the result; it never changes or deletes it.

What goes into slim.npz
  from branches.npz, unchanged: codes, scal_names, scal, pair, pair_names, agree, drm, ptr0
  mstat [5, n, 7] int32 for the branches D S M N R: per frame the mask's pixel count, number of connected pieces (8-connected),
        pixel count of the largest piece, and the mask rectangle x, y, w, h -- these replace the mask text files
        (masks.<branch>.txt), which make up about 29% of a result. mstat0 [7]: the same for the prompted frame's mask.
  first_box [4]: line 1 of boxes.txt (the prompt box). boxes_sha256: of boxes.txt. D's boxes themselves are in scal.
  verification_json, addon_json, exit_code: the run's own report, as text.
  the three 256-number vectors per branch and frame (ptr, raw, mem; about 66% of a result), by --vectors:
      f16   unchanged (float16)
      i8    each vector as int8 with its own scale (value = q * scale); cosines change by about 1e-4
      none  left out (the features built on them are then missing; everything else is unaffected)

usage: python3 -B slim_records.py <result folder | <key>.DAM4SAM.<mode>.tar.gz> <out .slim.npz> [--vectors f16|i8|none]
"""
import argparse, hashlib, io, json, sys, tarfile
from pathlib import Path

import numpy as np

GROUP = ['D', 'S', 'M', 'N', 'R']
VECTORS = ('ptr', 'raw', 'mem')
COPY = ('codes', 'scal_names', 'scal', 'pair', 'pair_names', 'agree', 'drm', 'ptr0')
FORMAT = 1


def decode_full(line):
    """VOT text mask 'm x,y,w,h,runs...' -> (x, y, boolean array [h, w]); empty -> (0, 0, None)"""
    a = np.array(line[1:].split(','), dtype=np.int64)
    x, y, w, h = (int(v) for v in a[:4])
    if w <= 0 or h <= 0:
        return 0, 0, None
    runs = a[4:]
    vals = np.zeros(len(runs), np.uint8); vals[1::2] = 1
    flat = np.repeat(vals, runs)
    if flat.size < w * h:
        flat = np.concatenate([flat, np.zeros(w * h - flat.size, np.uint8)])
    return x, y, flat[:w * h].reshape(h, w).astype(bool)


def pieces(m):
    """(number of 8-connected pieces, pixel count of the largest) of a boolean array with at least one True"""
    from scipy import ndimage
    lab, k = ndimage.label(m, structure=np.ones((3, 3), int))
    return int(k), int(np.bincount(lab.ravel())[1:].max())


def mask_stats(line):
    """[pixel count, pieces, largest piece, x, y, w, h] of one mask line (same numbers as the analysis code's mask_stats)"""
    if not line.startswith('m'):
        v = [float(t) for t in line.split(',')][:4]
        return [int(v[2] * v[3]), 1, int(v[2] * v[3]), int(v[0]), int(v[1]), int(v[2]), int(v[3])]
    x, y, m = decode_full(line)
    if m is None or not m.any():
        return [0, 0, 0, 0, 0, 0, 0]
    ys, xs = np.nonzero(m)
    k, big = pieces(m)
    return [int(m.sum()), k, big, x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]


def read_files(src):
    src = Path(src)
    if src.is_dir():
        return {str(p.relative_to(src)): p.read_bytes() for p in src.rglob('*') if p.is_file()}
    with tarfile.open(src) as t:
        return {m.name.lstrip('./'): t.extractfile(m).read() for m in t.getmembers() if m.isfile()}


def quantise(v):
    """float [.., d] -> (int8 [.., d], float32 scale [..]); value = q * scale; a vector with a missing number gets scale NaN"""
    v = np.asarray(v, np.float32)
    ok = np.isfinite(v).all(-1)
    peak = np.where(ok, np.abs(np.where(np.isfinite(v), v, 0)).max(-1), 0)
    scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
    q = np.where(ok[..., None], np.rint(np.where(np.isfinite(v), v, 0) / scale[..., None]), 0).astype(np.int8)
    return q, np.where(ok, scale, np.nan).astype(np.float32)


def restore(q, scale):
    return q.astype(np.float32) * scale[..., None]


def slim(files, vectors='i8'):
    z = np.load(io.BytesIO(files['branches.npz']))
    codes = z['codes'].tolist(); col = {c: j for j, c in enumerate(z['scal_names'].tolist())}
    scal = z['scal']; n = scal.shape[1]
    missing = [c for c in GROUP if c not in codes or f'masks.{c}.txt' not in files]
    if missing:
        raise ValueError(f'this result has no branch {missing}: not an mb_v1 / mb_v1e run of the second version')
    out = {k: z[k] for k in COPY if k in z.files}
    mstat = np.zeros((len(GROUP), n, 7), np.int32)
    flags_differ = rect_differ = 0
    for j, c in enumerate(GROUP):
        k = codes.index(c)
        ran = scal[k, :, col['ran']] == 1
        lines = files[f'masks.{c}.txt'].decode().splitlines()
        if len(lines) != n:
            raise ValueError(f'masks.{c}.txt has {len(lines)} lines, the record has {n} frames')
        flags_differ += sum((lines[t] != '-') != bool(ran[t]) for t in range(1, n))
        for t in np.flatnonzero(ran):
            mstat[j, t] = mask_stats(lines[t])
        rect_differ += int((mstat[j, ran][:, 3:7] != scal[k, ran][:, col['bx']:col['bx'] + 4].astype(np.int64)).any(1).sum())
    d0 = files['masks.D.txt'].decode().split('\n', 1)[0]
    has0 = d0.startswith('m') and d0 != 'm0,0,0,0,0'
    box_lines = files['boxes.txt'].decode().splitlines()
    dk = codes.index('D')
    b = np.array([[float(v) for v in l.split(',')] for l in box_lines[1:]]).reshape(-1, 4)
    out.update(mstat=mstat, mstat_codes=np.array(GROUP), mstat0=np.array(mask_stats(d0) if has0 else [0] * 7, np.int32), has_mstat0=np.array(has0),
               first_box=np.array([float(v) for v in box_lines[0].split(',')], np.float64), boxes_sha256=np.array(hashlib.sha256(files['boxes.txt']).hexdigest()),
               boxes_lines=np.array(len(box_lines)), d_rows_equal_boxes_txt=np.array(bool(len(b) == n - 1 and np.array_equal(b, scal[dk, 1:, col['bx']:col['bx'] + 4].astype(np.float64)))),
               mask_flags_differing_from_ran=np.array(flags_differ), mask_rectangles_differing_from_boxes=np.array(rect_differ),
               verification_json=np.array(files.get('verification.json', b'{}').decode()), addon_json=np.array(files.get('addon.json', b'{}').decode()),
               exit_code=np.array(files.get('job-exit-code.txt', b'').decode().strip()), slim_format=np.array(FORMAT), vectors=np.array(vectors))
    for name in VECTORS:
        if name not in z.files or vectors == 'none':
            continue
        if vectors == 'f16':
            out[name] = z[name]
        else:
            out[name + '_q'], out[name + '_s'] = quantise(z[name])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('result'); ap.add_argument('out')
    ap.add_argument('--vectors', choices=('f16', 'i8', 'none'), default='i8')
    a = ap.parse_args()
    out = slim(read_files(a.result), a.vectors)
    tmp = Path(a.out + '.part')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **out)
    tmp.replace(a.out)
    n = out['scal'].shape[1]
    print(f'{a.out}: {n} frames, {Path(a.out).stat().st_size / 1e6:.2f} MB ({Path(a.out).stat().st_size / n:.0f} bytes per frame), vectors {a.vectors}; '
          f'D rows equal boxes.txt: {bool(out["d_rows_equal_boxes_txt"])}; mask flags differing {int(out["mask_flags_differing_from_ran"])}; '
          f'mask rectangles differing from the recorded boxes {int(out["mask_rectangles_differing_from_boxes"])}')
    return 0 if bool(out['d_rows_equal_boxes_txt']) and int(out['mask_flags_differing_from_ran']) == 0 and int(out['mask_rectangles_differing_from_boxes']) == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
