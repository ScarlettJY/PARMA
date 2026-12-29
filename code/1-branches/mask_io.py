"""Minimal VOT text-mask writer; runs alternate zero/one in row-major order.

Format reference: votchallenge/toolkit v0.7.1, vot/region/io.py.
The tracking environment needs no additional VOT/notebook packages.
"""
import numpy as np


def encode_mask(mask):
    mask = np.asarray(mask, dtype=np.uint8)
    if mask.ndim != 2 or not np.all((mask == 0) | (mask == 1)):
        raise ValueError('Expected a two-dimensional binary mask')
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 'm0,0,0,0,0'
    x, y = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x + 1, int(ys.max()) - y + 1
    flat = mask[y:y+h, x:x+w].ravel(order='C')
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.concatenate(([0], boundaries, [flat.size]))).tolist()
    if flat[0]:
        lengths.insert(0, 0)
    return 'm' + ','.join(str(n) for n in [x, y, w, h, *lengths])
