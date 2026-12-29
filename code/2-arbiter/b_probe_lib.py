#!/usr/bin/env python3
"""Direction B, step 1: causal features of the archived stand-in branches, for the cue table and the selector probes.

Everything here is computed from boxes and masks of frames <= the current frame (no GT). GT enters only as the label /
the score. Definitions: LOG.md 2026-11-19 14:09 and 14:22 (written before any of this was run).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import b_common as C

GAP = 5                 # frames of full agreement that do not end a disagreement episode
WIN = 30                # frames of an episode the per-episode decision may look at
LONG = WIN + 1          # an episode needs at least this many frames to be decided on
TAU_GAIN = 0.002        # |gain| below this is "no difference"


def load(key):
    z = np.load(C.CACHE / 'boxes' / f'{key}.npz', allow_pickle=False)
    d = {k: z[k] for k in z.files}
    m = np.load(C.CACHE / 'masks' / f'{key}.npz', allow_pickle=False)
    d.update(area_px=m['area'], ncomp=m['ncomp'].astype(float), big=m['big'], tight=m['tight'])
    d['key'] = key
    return d


def roll_mean(x, w):
    return pd.Series(x).rolling(w, min_periods=1).mean().to_numpy()


def roll_med_prev(x, w, first):
    """median of the w frames BEFORE each frame (NaN entries skipped); frames with no history get `first`"""
    s = pd.Series(x).rolling(w, min_periods=1).median().shift(1).ffill()
    return s.fillna(first).to_numpy()


def run_start(o):
    """o: bool [n] -> index of the first frame of the current True-run (-1 where o is False)"""
    n = len(o); idx = np.arange(n)
    start = o & ~np.concatenate([[False], o[:-1]])
    t0 = np.maximum.accumulate(np.where(start, idx, -1))
    return np.where(o, t0, -1)


def prep(d, idx):
    """per-sequence arrays for one group of stand-in branches (idx: indices into C.ORDER, the first one is the leader)"""
    B = d['B'][idx]; E = d['E'][idx]; V = d['V'][idx]; O = d['O'][idx]
    m, n = E.shape
    A = C.agreement(B, E)
    lab = C.clusters(A, C.TAU)
    code, sizes = C.shape_code(lab)
    ar = np.arange(n)
    csize = sizes[lab, ar]                                            # size of each member's cluster
    nclus = (sizes > 0).sum(0)
    big = sizes.max(0)
    Wimg, Himg = float(d['size'][0]), float(d['size'][1])
    area = np.where(E, 0.0, B[..., 2] * B[..., 3])
    la = np.log(np.maximum(area, 1.0))
    self_iou = np.ones((m, n)); self_iou[:, 1:] = C.iou_xywh(B[:, 1:], B[:, :-1])
    cx, cy = B[..., 0] + B[..., 2] / 2, B[..., 1] + B[..., 3] / 2
    vx = np.zeros((m, n)); vy = np.zeros((m, n))
    if n > 6:
        ok = ~E[:, 5:-1] & ~E[:, :-6]                                 # boxes at t-1 and t-6
        vx[:, 6:] = np.where(ok, (cx[:, 5:-1] - cx[:, :-6]) / 5, 0.0)
        vy[:, 6:] = np.where(ok, (cy[:, 5:-1] - cy[:, :-6]) / 5, 0.0)
    pred = np.zeros_like(B)
    pred[:, 1:] = B[:, :-1]
    pred[:, 1:, 0] += vx[:, 1:]; pred[:, 1:, 1] += vy[:, 1:]
    cv_iou = np.ones((m, n)); cv_iou[:, 1:] = C.iou_xywh(pred[:, 1:], B[:, 1:])
    tb = d['tight'][idx]
    apx = d['area_px'][idx]
    fill = np.where(E, np.nan, apx / np.maximum(tb[..., 2] * tb[..., 3], 1.0))
    ncomp = np.where(E, np.nan, d['ncomp'][idx])
    bigsh = np.where(E, np.nan, d['big'][idx] / np.maximum(apx, 1.0))
    la_nan = np.where(E, np.nan, la)
    F = {}
    F['empty'] = E.astype(float)
    F['self_iou'] = self_iou
    F['self_iou10'] = np.stack([roll_mean(self_iou[i], 10) for i in range(m)])
    F['self_iou30'] = np.stack([roll_mean(self_iou[i], 30) for i in range(m)])
    F['cv_iou'] = cv_iou
    la_med = np.stack([roll_med_prev(la_nan[i], 30, la[i, 0]) for i in range(m)])
    F['d_la'] = np.where(E, 0.0, la - la_med)
    F['d_la_init'] = np.where(E, 0.0, la - la[:, :1])
    with np.errstate(divide='ignore', invalid='ignore'):
        asp = np.log(np.maximum(B[..., 2], 1e-3) / np.maximum(B[..., 3], 1e-3))
    F['d_aspect'] = np.where(E, 0.0, asp - asp[:, :1])
    F['relsize'] = 0.5 * np.log(np.maximum(area, 1.0) / (Wimg * Himg))
    F['empty30'] = np.stack([roll_mean(E[i].astype(float), 30) for i in range(m)])
    inbig = (csize == big).astype(float)
    F['inbig30'] = np.stack([roll_mean(inbig[i], 30) for i in range(m)])
    F['inbig150'] = np.stack([roll_mean(inbig[i], 150) for i in range(m)])
    # mask shape
    fill_med = np.stack([roll_med_prev(fill[i], 30, np.nan) for i in range(m)])
    nc_med = np.stack([roll_med_prev(ncomp[i], 30, np.nan) for i in range(m)])
    bg_med = np.stack([roll_med_prev(bigsh[i], 30, np.nan) for i in range(m)])
    F['fill'] = np.nan_to_num(fill, nan=0.0)
    F['ncomp'] = np.nan_to_num(ncomp, nan=0.0)
    F['bigsh'] = np.nan_to_num(bigsh, nan=1.0)
    F['d_fill'] = np.nan_to_num(fill - fill_med, nan=0.0)
    F['d_ncomp'] = np.nan_to_num(ncomp - nc_med, nan=0.0)
    F['d_bigsh'] = np.nan_to_num(bigsh - bg_med, nan=0.0)
    # state relative to the leader
    out = lab != lab[0]                                               # member is outside the leader's cluster
    t0 = np.stack([run_start(out[i]) for i in range(m)])              # [m, n], -1 when inside
    age = np.where(out, ar - t0 + 1, 0)
    multi = out.any(0)
    multi[0] = False
    return {'key': d['key'], 'n': n, 'm': m, 'B': B, 'E': E, 'V': V, 'O': O, 'A': A, 'lab': lab, 'sizes': sizes, 'csize': csize, 'nclus': nclus,
            'F': F, 'out': out, 't0': t0, 'age': age, 'multi': multi, 'present': d['present'], 'den': float(d['den']), 'la': la,
            'la_nan': la_nan, 'fill_nan': fill, 'ncomp_nan': ncomp, 'bigsh_nan': bigsh}


# ------------------------------------------------------------------ selector probe S1: one row per (frame, cluster representative)
S1_SETS = {
    'a': ['csize', 'nclus', 'is_leader_cluster', 'opp_size', 'inbig30', 'inbig150'],
    'b': ['empty', 'self_iou', 'self_iou10', 'self_iou30', 'cv_iou', 'd_la', 'd_la_init', 'd_aspect', 'relsize', 'empty30', 'age_log',
          'own_cont_on', 'opp_cont_on', 'own_cv_on', 'opp_cv_on', 'own_emp_on', 'opp_emp_on', 'own_drift', 'opp_drift', 'log_t'],
    'c': ['fill', 'ncomp', 'bigsh', 'd_fill', 'd_ncomp', 'd_bigsh'],
}


def s1_names(sets, m):
    names = []
    for s in sets:
        names += S1_SETS[s]
        if s == 'a':
            names += [f'has_member_{j}' for j in range(m)]
    return names


def s1_rows(P, sets, need_present):
    """feature rows of every cluster representative on every multi-cluster frame.
    Returns X [rows, f], rep index [rows], frame [rows], y = frame value of the representative."""
    m, n = P['m'], P['n']
    lab, sizes, F, out, t0, age = P['lab'], P['sizes'], P['F'], P['out'], P['t0'], P['age']
    ar = np.arange(n)
    sel = P['multi'] & (P['present'] if need_present else True)
    opp = age.argmax(0)                                               # the member that has been outside the leader's cluster longest
    Xs, Rs, Ts, Ys = [], [], [], []
    for r in range(m):
        f = np.flatnonzero(sel & (lab[r] == r))
        if not len(f):
            continue
        cols = {}
        cols['csize'] = sizes[r, f].astype(float)
        cols['nclus'] = P['nclus'][f].astype(float)
        cols['is_leader_cluster'] = np.full(len(f), float(r == 0))
        others = np.delete(sizes[:, f], r, 0)
        cols['opp_size'] = others.max(0).astype(float)
        for j in range(m):
            cols[f'has_member_{j}'] = (lab[j, f] == r).astype(float)
        for k in ('inbig30', 'inbig150', 'empty', 'self_iou', 'self_iou10', 'self_iou30', 'cv_iou', 'd_la', 'd_la_init', 'd_aspect', 'relsize',
                  'empty30', 'fill', 'ncomp', 'bigsh', 'd_fill', 'd_ncomp', 'd_bigsh'):
            cols[k] = F[k][r, f]
        if r == 0:                                                    # the leader: its opponent is the longest-running dissenter
            o = opp[f]; start = t0[o, f]; a_ = age[o, f]
            own_i, opp_i = np.zeros(len(f), int), o
        else:
            start = t0[r, f]; a_ = age[r, f]
            own_i, opp_i = np.full(len(f), r), np.zeros(len(f), int)
        st = np.maximum(start, 1)                                     # start >= 1 whenever the member is outside (frame 0 always agrees)
        cols['age_log'] = np.log1p(a_.astype(float))
        cols['own_cont_on'] = F['self_iou'][own_i, st]; cols['opp_cont_on'] = F['self_iou'][opp_i, st]
        cols['own_cv_on'] = F['cv_iou'][own_i, st]; cols['opp_cv_on'] = F['cv_iou'][opp_i, st]
        cols['own_emp_on'] = F['empty'][own_i, st]; cols['opp_emp_on'] = F['empty'][opp_i, st]
        cols['own_drift'] = C.iou_xywh(P['B'][own_i, f], P['B'][own_i, st - 1])
        cols['opp_drift'] = C.iou_xywh(P['B'][opp_i, f], P['B'][opp_i, st - 1])
        cols['log_t'] = np.log1p(f.astype(float))
        Xs.append(np.column_stack([cols[c] for c in s1_names(sets, m)]))
        Rs.append(np.full(len(f), r)); Ts.append(f); Ys.append(P['V'][r, f])
    if not Xs:
        return np.zeros((0, len(s1_names(sets, m)))), np.zeros(0, int), np.zeros(0, int), np.zeros(0)
    return np.concatenate(Xs), np.concatenate(Rs), np.concatenate(Ts), np.concatenate(Ys)


def s1_policy(P, pred, R, T, smooth):
    """choice [n] (index of the member whose effective box is output) from the predicted values of the representatives"""
    m, n = P['m'], P['n']
    ar = np.arange(n)
    rep_pred = np.full((m, n), -np.inf)
    rep_pred[R, T] = pred
    mem = rep_pred[P['lab'], ar]                                      # every member gets the prediction of its representative
    multi = P['multi']
    if smooth:
        z = np.where(multi[None] & np.isfinite(mem), mem, 0.0)
        z = np.stack([roll_mean(z[i], smooth) for i in range(m)])
        pick = z.argmax(0)
    else:
        pick = np.where(np.isfinite(mem), mem, -np.inf).argmax(0)
    return np.where(multi, P['lab'][pick, ar], 0)


# ------------------------------------------------------------------ episodes and the per-episode decision (cue table, probe S2)
CUES = ['support', 'who_moved', 'extrapolation', 'area_jump', 'says_empty', 'smoothness', 'mask_components', 'fill_change', 'largest_component', 'stays_near']


def episodes(P):
    return C.runs_of(P['multi'], GAP)


def pair_cues(P, s, e):
    """for a long episode [s, e]: one record per member that is outside the leader's cluster on more than half of the first WIN
    frames: (member, cues [10] computed from frames < s + WIN only, gain of following it from frame s + WIN to e)"""
    out_rows = []
    if e - s + 1 < LONG:
        return out_rows
    m = P['m']; F = P['F']; lab = P['lab']; V = P['V']; ar = np.arange(P['n'])
    w = slice(s, s + WIN)
    for i in range(1, m):
        o = P['out'][i, w]
        if o.mean() <= 0.5:
            continue
        t0 = s + int(np.argmax(o))                                    # first frame of the window on which they are apart
        pre10 = slice(max(t0 - 10, 0), t0); post10 = slice(t0, min(t0 + 10, s + WIN)); pre30 = slice(max(t0 - 30, 0), t0)

        def med(x, sl, default):
            v = x[sl]; v = v[np.isfinite(v)]
            return float(np.median(v)) if len(v) else default

        def jump(k):
            a0 = med(P['la_nan'][k], pre10, np.nan); a1 = med(P['la_nan'][k], post10, np.nan)
            return abs(a1 - a0) if np.isfinite(a0) and np.isfinite(a1) else 3.0     # an empty side counts as a large jump

        def fillch(k):
            a0 = med(P['fill_nan'][k], pre30, np.nan); a1 = med(P['fill_nan'][k], w, np.nan)
            return abs(a1 - a0) if np.isfinite(a0) and np.isfinite(a1) else 0.5

        def wmean(x, k, default):
            v = x[k, w]
            return float(np.where(np.isfinite(v), v, default).mean())

        cues = [
            P['csize'][i, w].mean() - P['csize'][0, w].mean(),                              # support
            F['self_iou'][i, t0] - F['self_iou'][0, t0],                                    # who moved on the split frame
            F['cv_iou'][i, t0] - F['cv_iou'][0, t0],                                        # constant-velocity extrapolation
            jump(0) - jump(i),                                                              # area jump (the leader's minus the member's)
            P['E'][0, w].mean() - P['E'][i, w].mean(),                                      # says empty
            F['self_iou'][i, w].mean() - F['self_iou'][0, w].mean(),                        # smoothness
            wmean(P['ncomp_nan'], 0, 1.0) - wmean(P['ncomp_nan'], i, 1.0),                  # mask components
            fillch(0) - fillch(i),                                                          # fill-ratio change
            wmean(P['bigsh_nan'], i, 1.0) - wmean(P['bigsh_nan'], 0, 1.0),                  # share of the largest component
            float(C.iou_xywh(P['B'][i, s + WIN - 1], P['B'][i, t0 - 1]) - C.iou_xywh(P['B'][0, s + WIN - 1], P['B'][0, t0 - 1])),   # stays near
        ]
        f = np.arange(s + WIN, e + 1)
        gain = float((V[lab[i, f], f] - V[0, f]).sum() / P['den'])
        out_rows.append((i, np.array(cues, float), gain))
    return out_rows


def s2_policy(P, decide):
    """choice [n]: the leader, except from frame s + WIN to the end of every long episode in which decide(P, s, e, rows)
    returns a member index (then: that member's cluster representative per frame)"""
    n = P['n']; choice = np.zeros(n, int); log = []
    for s, e in episodes(P):
        rows = pair_cues(P, s, e)
        if not rows:
            continue
        i = decide(rows)
        if i is None:
            continue
        f = np.arange(s + WIN, e + 1)
        choice[f] = P['lab'][i, f]
        log.append((s, e, i, [g for j, _, g in rows if j == i][0]))
    return choice, log


def value(P, choice):
    return float(P['V'][choice, np.arange(P['n'])].sum() / P['den'])


def bounds(P):
    ar = np.arange(P['n'])
    rep = P['V'][P['lab'], ar]
    lead = P['V'][0].sum() / P['den']
    clus = rep.max(0).sum() / P['den']
    S = P['A'].sum(0) - 1.0
    med = P['V'][S.argmax(0), ar].sum() / P['den']
    ep30 = lead
    for s, e in episodes(P):
        if s + WIN <= e:
            g = (rep[1:, s + WIN:e + 1] - P['V'][0, s + WIN:e + 1]).sum(1) / P['den']
            ep30 += max(0.0, g.max()) if len(g) else 0.0
    return {'leader': float(lead), 'cluster': float(clus), 'medoid': float(med), 'episode30': float(ep30)}


def follow_unless(P, K=3):
    """the leader's box unless at least K others agree with each other (pairwise >= TAU) and all disagree with the leader;
    then the member of that group that agrees most with the rest of the group (ties -> lowest index). No GT."""
    import itertools
    A = P['A']; m, n = P['m'], P['n']
    choice = np.zeros(n, int); done = np.zeros(n, bool)
    others = list(range(1, m))
    for size in range(len(others), K - 1, -1):
        for g in itertools.combinations(others, size):
            ok = ~done
            for i in g:
                ok &= A[0, i] < C.TAU
            for i, j in itertools.combinations(g, 2):
                ok &= A[i, j] >= C.TAU
            if ok.any():
                S = np.stack([sum(A[i, j] for j in g if j != i) for i in g])
                choice[ok] = np.array(g)[S.argmax(0)][ok]
                done |= ok
    return choice
