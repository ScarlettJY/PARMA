#!/usr/bin/env python3
"""Build the local cache the direction-B analyses read (the snapshot itself is only read).

usage: python3 -B b_cache.py boxes [--datasets LaSOT LaSOT-ext UAV123 NFS] [--workers 12]
       python3 -B b_cache.py masks [--datasets ...] [--workers 12]

boxes  cache/boxes/<key>.npz: raw boxes B [5, n, 4], empty flags E, effective boxes F, overlap O, frame values V, denominator,
       GT, frames that can score, archived AUC, image size. The archived AUC of all five models is asserted (< 1e-9).
masks  cache/masks/<key>.npz: per model and frame, from the archived VOT text masks (native/<model>/<sequence>.txt):
         area      foreground pixels
         ncomp     number of 8-connected components
         big       pixels of the largest component
         bigbox    tight box (x, y, w, h; w = max - min + 1) of the largest component
         tight     tight box of all foreground pixels (must equal the archived box up to the model's own convention)
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import b_common as C


def one_boxes(key):
    out = C.CACHE / 'boxes' / f'{key}.npz'
    if out.exists():
        return key, 'kept'
    d = C.analyse(key)
    seqj = json.loads((C.SNAP / 'sequences' / key / 'sequence.json').read_text())
    np.savez_compressed(out, key=key, dataset=d['dataset'], B=d['B'], E=d['E'], F=d['F'], O=d['O'], V=d['V'], den=d['den'], gt=d['gt'],
                        present=d['present'], arch=d['arch'], size=np.array(seqj['image_size'], float), models=np.array(C.ORDER))
    return key, 'built'


def decode_full(line):
    """VOT text mask 'm x,y,w,h,runs...' -> (x, y, boolean array [h, w]) ; empty -> (0, 0, None)"""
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


def mask_stats(line):
    """(area, ncomp, big, bigbox[4], tight[4]) of one archived mask line; a rectangle line (not 'm...') counts as a filled box"""
    from scipy import ndimage
    if not line.startswith('m'):
        v = [float(t) for t in line.split(',')][:4]
        return v[2] * v[3], 1, v[2] * v[3], v, v
    x, y, m = decode_full(line)
    if m is None or not m.any():
        return 0, 0, 0, [0, 0, 0, 0], [0, 0, 0, 0]
    ys, xs = np.nonzero(m)
    tight = [x + int(xs.min()), y + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    lab, k = ndimage.label(m, structure=np.ones((3, 3), int))
    if k == 1:
        return int(m.sum()), 1, int(m.sum()), tight, tight
    cnt = np.bincount(lab.ravel())[1:]
    b = int(cnt.argmax()) + 1
    sl = ndimage.find_objects(lab, max_label=b)[b - 1]
    bigbox = [x + sl[1].start, y + sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start]
    return int(m.sum()), int(k), int(cnt.max()), bigbox, tight


def one_masks(key):
    out = C.CACHE / 'masks' / f'{key}.npz'
    if out.exists():
        return key, 'kept', 0
    seq = C.SNAP / 'sequences' / key
    summ = json.loads((seq / 'summary.json').read_text())['models']
    n = json.loads((seq / 'metadata.json').read_text())['frame_count']
    M = len(C.ORDER)
    area = np.zeros((M, n)); ncomp = np.zeros((M, n), np.int32); big = np.zeros((M, n)); bigbox = np.zeros((M, n, 4)); tight = np.zeros((M, n, 4))
    mism = 0
    for i, m in enumerate(C.ORDER):
        lines = (seq / summ[m]['native']['path']).read_text().splitlines()
        assert len(lines) == n, (key, m, len(lines), n)
        for t, ln in enumerate(lines):
            area[i, t], ncomp[i, t], big[i, t], bigbox[i, t], tight[i, t] = mask_stats(ln)
        arch = np.loadtxt(seq / summ[m]['boxes']['path'], delimiter=',', ndmin=2)
        inclusive = m not in ('SAMURAI', 'HiM2SAM')                    # the archive's per-model box convention (runner.py)
        ref = tight.copy()[i]
        if not inclusive:
            nz = ref[:, 2] > 0
            ref[nz, 2:] -= 1
        mism += int((np.abs(ref[1:] - arch[1:]).max(1) > 0.5).sum())
    np.savez_compressed(out, key=key, area=area, ncomp=ncomp, big=big, bigbox=bigbox, tight=tight, models=np.array(C.ORDER), box_mismatch_frames=mism)
    return key, 'built', mism


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['boxes', 'masks'])
    ap.add_argument('--datasets', nargs='+', default=C.BOX_DATASETS)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    (C.CACHE / a.what).mkdir(parents=True, exist_ok=True)
    keys = [k for ds in a.datasets for k in C.keys_of(ds)][:a.limit]
    fn = one_boxes if a.what == 'boxes' else one_masks
    done = built = mism = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(fn, keys, chunksize=2):
            done += 1; built += int(r[1] == 'built'); mism += (r[2] if len(r) > 2 else 0)
            if done % 100 == 0 or done == len(keys):
                print(f'{a.what}: {done} / {len(keys)} ({built} built)', flush=True)
    if a.what == 'masks':
        print(f'frames whose mask box differs from the archived box by more than half a pixel (built now): {mism}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
