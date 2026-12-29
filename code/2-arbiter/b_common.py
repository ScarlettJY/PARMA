#!/usr/bin/env python3
"""Direction B (multi-branch arbitration): shared helpers for the no-GPU analyses of the archived five-baseline snapshot.

The snapshot (五Benchmark五模型汇总-20261117) is read only. Everything here is deterministic numpy.

Definitions (fixed in LOG.md 2026-11-19 14:09 before any number was computed):
  candidates      the five archived baselines, fixed order ORDER (= priority order, best archived LaSOT model first)
  effective box   a model's own stream after the scorer's carry-forward of invalid boxes (and frame 0 := GT)
  frame value     the frame's exact share of the pinned scorer's success AUC:  #{t in 0, .05, .., 1 : overlap > t} / 21
                  (the sequence AUC is the sum of the frame values divided by the scorer's denominator)
  agreement       two candidates agree on a frame if both raw boxes are non-empty with IoU >= TAU, or both are empty
  cluster         connected component of the agreement graph; its label is the lowest index in it (= its representative)
  on target       GT present, raw output non-empty and overlap with GT >= ON_TARGET
"""
from __future__ import annotations

import csv, importlib.util, json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CV = HERE.parent
SNAP = CV / '五Benchmark五模型汇总-20261117'
CACHE = HERE / 'cache'
ORDER = ['SENTRY-D4S', 'DAM4SAM', 'SAMURAI', 'HiM2SAM', 'SAM2.1']
TAU = 0.5
ON_TARGET = 0.3
THR = np.arange(21, dtype=float) / 20
BOX_DATASETS = ['LaSOT', 'LaSOT-ext', 'UAV123', 'NFS']
V_FILE = CV / 'Fable探索-20261118' / 'judge' / 'lasot-subset-V.json'


# ------------------------------------------------------------------ snapshot access
def inventory():
    return list(csv.DictReader((SNAP / 'all-sequences.csv').open(encoding='utf-8-sig')))


def keys_of(dataset):
    return [r['key'] for r in inventory() if r['dataset'] == dataset]


def lasot_split():
    """V (45), untouched-and-not-V (222), touched before V was drawn (13). From the file the main window wrote."""
    d = json.loads(V_FILE.read_text())
    pop = set()
    for s in d['strata'].values():
        pop |= set(s['sample']) | set(s['reserve_in_order'])
    v = set(d['keys'])
    allk = set(keys_of('LaSOT'))
    assert v <= pop <= allk and len(v) == 45 and len(pop) == 267 and len(allk) == 280
    return {'V': sorted(v), 'rest222': sorted(pop - v), 'touched13': sorted(allk - pop)}


def v_design():
    """V was drawn by strata of the archived DAM4SAM off-target share: {key: (stratum, population of the stratum, sample size)}"""
    d = json.loads(V_FILE.read_text())
    return {k: (name, s['population'], len(s['sample'])) for name, s in d['strata'].items() for k in s['sample']}


def design_mean(values):
    """values: {V key: number}. Estimate of the mean over the 267 LaSOT sequences V was drawn from (each sequence weighted by
    population / sample size of its stratum), with the stratified standard error. Needs all 45 sequences."""
    des = v_design()
    assert set(values) == set(des), 'the design estimate needs exactly the 45 sequences of V'
    N = sum(pop for _, pop, _ in {v[0]: v for v in des.values()}.values())
    mean = var = 0.0
    for name in sorted({v[0] for v in des.values()}):
        x = np.array([values[k] for k, v in des.items() if v[0] == name], float)
        pop = next(v[1] for v in des.values() if v[0] == name)
        mean += pop / N * x.mean()
        var += (pop / N) ** 2 * (x.var(ddof=1) / len(x)) * (1 - len(x) / pop)
    return float(mean), float(np.sqrt(var))


def design_mean_both(values):
    """design_mean with both standard errors: (estimate, s.e. WITHOUT the finite-population correction, s.e. with it).
    Shared convention since 2026-11-19 18:54: report the first s.e., the corrected one in brackets; decisions use the first."""
    des = v_design()
    assert set(values) == set(des), 'the design estimate needs exactly the 45 sequences of V'
    N = sum(pop for _, pop, _ in {v[0]: v for v in des.values()}.values())
    mean = var = var_fpc = 0.0
    for name in sorted({v[0] for v in des.values()}):
        x = np.array([values[k] for k, v in des.items() if v[0] == name], float)
        pop = next(v[1] for v in des.values() if v[0] == name)
        mean += pop / N * x.mean()
        var += (pop / N) ** 2 * (x.var(ddof=1) / len(x))
        var_fpc += (pop / N) ** 2 * (x.var(ddof=1) / len(x)) * (1 - len(x) / pop)
    return float(mean), float(np.sqrt(var)), float(np.sqrt(var_fpc))


def load_scorer(key):
    seq = SNAP / 'sequences' / key
    spec = importlib.util.spec_from_file_location('scorer_' + key.replace('-', '_'), seq / 'scorer.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_sequence(key, models=ORDER):
    """raw boxes [m, n, 4] (float64, as archived), metadata dict, archived success AUC per model"""
    seq = SNAP / 'sequences' / key
    meta = json.loads((seq / 'metadata.json').read_text())
    summ = json.loads((seq / 'summary.json').read_text())['models']
    B = np.stack([np.loadtxt(seq / summ[m]['boxes']['path'], delimiter=',', ndmin=2) for m in models])
    arch = np.array([summ[m]['evaluation']['metrics']['success_AUC'] for m in models])
    assert B.shape[1] == meta['frame_count'] == len(meta['groundtruth_xywh']), key
    return B, meta, arch


def gt_array(meta):
    return np.array([[v if v is not None else np.nan for v in (b if b is not None else [np.nan] * 4)] for b in meta['groundtruth_xywh']], float)


# ------------------------------------------------------------------ the pinned scorer, per frame
def frame_overlap(stream, meta):
    """The pinned scorer's per-frame overlap for one stream of boxes (a literal port of scorer.evaluate /
    scorer._evaluate_uav up to the overlap vector). Returns (overlap [n] with -1 on frames that cannot score,
    effective boxes [n, 4] after carry-forward and frame 0 := GT, denominator)."""
    pred = np.asarray(stream, dtype=np.float64).copy()
    gt = np.asarray(meta['groundtruth_xywh'], dtype=np.float64) if not isinstance(meta['groundtruth_xywh'], np.ndarray) else meta['groundtruth_xywh'].astype(np.float64)
    n = len(gt)
    assert pred.shape == gt.shape == (n, 4)
    dataset = meta['dataset']
    if dataset == 'UAV123':
        for i in range(1, n):
            bad = (np.isnan(pred[i]) | (pred[i, 2] <= 0) | (pred[i, 3] <= 0)) & ~np.isnan(gt[i])
            if np.all(bad):
                pred[i] = pred[i - 1]
        pred[0] = gt[0]
        valid = (gt > 0).all(axis=1)
        overlap = np.full(n, -1.0)
        a, b = pred[valid], gt[valid]
        lo = np.maximum(a[:, :2], b[:, :2]); hi = np.minimum(a[:, :2] + a[:, 2:] - 1, b[:, :2] + b[:, 2:] - 1)
        inter = np.maximum(0, hi - lo + 1).prod(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            overlap[valid] = inter / (a[:, 2:].prod(axis=1) + b[:, 2:].prod(axis=1) - inter)
        return overlap, pred, n + np.finfo(np.float64).eps
    lasot = dataset in ['LaSOT', 'LaSOT-ext']
    for i in range(1, n):
        if (not np.isfinite(pred[i]).all() or (pred[i, 2:] <= 0).any()) and np.isfinite(gt[i]).all():
            pred[i] = pred[i - 1]
    pred[0] = gt[0]
    explicit_absence = lasot and ('full_occlusion' in meta or 'out_of_view' in meta)
    visible = np.ones(n, dtype=bool) if explicit_absence else np.asarray(meta.get('visible', [True] * n), bool)
    if 'full_occlusion' in meta:
        visible = visible & ~np.asarray(meta['full_occlusion'], bool)
    if 'out_of_view' in meta:
        visible = visible & ~np.asarray(meta['out_of_view'], bool)
    active = visible if lasot else np.ones(n, dtype=bool)
    a, b = pred[active], gt[active]
    valid = np.isfinite(b).all(1) & ((b > 0).all(1) if lasot else (b[:, 2:] > 0).all(1))
    lo = np.maximum(a[:, :2], b[:, :2]); hi = np.minimum(a[:, :2] + a[:, 2:] - 1, b[:, :2] + b[:, 2:] - 1)
    inter = np.maximum(hi - lo + 1, 0).prod(1); union = a[:, 2:].prod(1) + b[:, 2:].prod(1) - inter
    with np.errstate(invalid='ignore', divide='ignore'):
        ov = inter / union
    ov[~valid] = -1
    overlap = np.full(n, -1.0)
    overlap[active] = ov
    return overlap, pred, float(n)


def frame_value(overlap):
    """share of the success AUC carried by each frame: #{thresholds strictly below the overlap} / 21 (NaN counts as 0)"""
    o = np.asarray(overlap, float)
    with np.errstate(invalid='ignore'):
        return (o[..., None] > THR).sum(-1) / len(THR)


def empty_flags(B):
    """[.., n] True where the raw box is not a valid box"""
    return ~np.isfinite(B).all(-1) | (B[..., 2] <= 0) | (B[..., 3] <= 0)


# ------------------------------------------------------------------ geometry between candidates
def iou_xywh(a, b):
    """plain IoU of xywh boxes, broadcast over leading dims; invalid boxes give 0"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ax2, ay2, bx2, by2 = a[..., 0] + a[..., 2], a[..., 1] + a[..., 3], b[..., 0] + b[..., 2], b[..., 1] + b[..., 3]
    with np.errstate(invalid='ignore'):
        iw = np.clip(np.minimum(ax2, bx2) - np.maximum(a[..., 0], b[..., 0]), 0, None)
        ih = np.clip(np.minimum(ay2, by2) - np.maximum(a[..., 1], b[..., 1]), 0, None)
        inter = iw * ih
        ua = np.clip(a[..., 2], 0, None) * np.clip(a[..., 3], 0, None) + np.clip(b[..., 2], 0, None) * np.clip(b[..., 3], 0, None) - inter
        ok = (a[..., 2] > 0) & (a[..., 3] > 0) & (b[..., 2] > 0) & (b[..., 3] > 0) & (ua > 0) & np.isfinite(ua)
        return np.where(ok, inter / np.where(ok, ua, 1), 0.0)


def agreement(B, E=None):
    """A [m, m, n]: IoU of the raw boxes; two empty outputs agree fully (1), one empty and one not disagree (0)"""
    m, n = B.shape[0], B.shape[1]
    E = empty_flags(B) if E is None else E
    A = np.ones((m, m, n))
    for i in range(m):
        for j in range(i + 1, m):
            v = np.where(E[i] & E[j], 1.0, np.where(E[i] | E[j], 0.0, iou_xywh(B[i], B[j])))
            A[i, j] = A[j, i] = v
    return A


def clusters(A, tau=TAU):
    """labels [m, n]: per frame the lowest candidate index of the connected component (edges: agreement >= tau)"""
    m, n = A.shape[0], A.shape[2]
    lab = np.repeat(np.arange(m)[:, None], n, 1)
    edge = A >= tau
    for _ in range(m - 1):
        for i in range(m):
            for j in range(i + 1, m):
                mn = np.minimum(lab[i], lab[j])
                lab[i] = np.where(edge[i, j], mn, lab[i]); lab[j] = np.where(edge[i, j], mn, lab[j])
    return lab


def shape_code(lab):
    """per frame the cluster sizes in descending order as an int, e.g. 41 for 4+1, 311 for 3+1+1, 5 for all agree"""
    m, n = lab.shape
    sizes = np.stack([(lab == k).sum(0) for k in range(m)])          # [m, n], size of the cluster whose representative is k
    s = -np.sort(-sizes, 0)
    code = np.zeros(n, np.int64)
    for k in range(m):
        code = np.where(s[k] > 0, code * 10 + s[k], code)
    return code, sizes


def runs_of(flag, max_gap=0):
    """maximal runs of True in a boolean vector; runs separated by at most max_gap False frames are merged.
    Returns a list of (start, end) inclusive."""
    f = np.asarray(flag, bool)
    idx = np.flatnonzero(f)
    if not len(idx):
        return []
    out = []
    s = p = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - p - 1 > max_gap:
            out.append((s, p)); s = i
        p = i
    out.append((s, p))
    return out


# ------------------------------------------------------------------ one sequence, everything needed downstream
def analyse(key, models=ORDER, check=True):
    """dict with raw boxes B, empty flags E, effective boxes F, overlap O, frame values Vv [m, n], denominator, GT,
    gt_present [n], agreement A. With check=True the per-frame split must reproduce the archived AUC of every model."""
    B, meta, arch = load_sequence(key, models)
    n = B.shape[1]
    gt = gt_array(meta)
    meta_np = dict(meta); meta_np['groundtruth_xywh'] = gt
    O = np.zeros((len(models), n)); F = np.zeros_like(B); den = None
    for i in range(len(models)):
        O[i], F[i], den = frame_overlap(B[i], meta_np)
    Vv = frame_value(O)
    if check:
        got = Vv.sum(1) / den
        assert np.abs(got - arch).max() < 1e-9, (key, got, arch)
    E = empty_flags(B)
    present = O.max(0) >= 0                                           # frames that can score (same for every stream)
    present[0] = False                                                # frame 0 is given
    return {'key': key, 'dataset': meta['dataset'], 'n': n, 'B': B, 'E': E, 'F': F, 'O': O, 'V': Vv, 'den': den, 'gt': gt,
            'present': present, 'A': agreement(B, E), 'arch': arch, 'meta': meta}


def compose_value(Vv, choice):
    """sum of the frame values of the chosen candidate per frame (divide by the denominator to get the AUC)"""
    return Vv[choice, np.arange(Vv.shape[1])].sum()
