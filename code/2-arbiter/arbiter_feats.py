#!/usr/bin/env python3
"""Direction B: the inputs of the first arbiter, built from one run's branch records (LOG.md 2026-11-19 15:12, written before
any record existed). Every value of frame t uses frames <= t only; GT enters only as the regression target / the score.

Rows: one per (frame with more than one cluster among D, S, M, N, R; cluster representative). Four nested levels of columns:
  1  geometry and disagreement structure (b_probe_lib.s1_rows a + b + c, without the frame number; the "frames apart" count capped)
  2  + the model's own scores
  3  + how the branches see each other
  4  + appearance
"""
from __future__ import annotations

import io

import numpy as np

import b_common as C
import b_probe_lib as L

GROUP = ['D', 'S', 'M', 'N', 'R']
AGE_CAP = 1500                       # the training records are the first 1,000-1,500 frames of a sequence
EMA = 0.98


def load_records(files):
    """the arrays of one run: branches.npz of a cluster result, or slim.npz written by mb/slim_records.py (int8 vectors restored)"""
    z = np.load(io.BytesIO(files['slim.npz' if 'slim.npz' in files else 'branches.npz']))
    rec = {k: z[k] for k in z.files}
    for name in ('ptr', 'raw', 'mem'):
        if name + '_q' in rec:
            rec[name] = rec.pop(name + '_q').astype(np.float32) * rec.pop(name + '_s')[..., None]
    return rec


def _cos(a, b):
    """cosine of the rows of a [n, d] with b ([d] or [n, d]); NaN rows give NaN"""
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    num = (a * b).sum(-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, num / den, np.nan)


def _ema_template(x, update):
    """template[t] = exponential mean of the rows x[s] with s < t and update[s]; NaN until the first update"""
    n, d = x.shape
    out = np.full((n, d), np.nan, np.float32)
    cur = None
    for t in range(n):
        if cur is not None:
            out[t] = cur
        if update[t] and np.isfinite(x[t]).all():
            cur = x[t].astype(np.float32) if cur is None else EMA * cur + (1 - EMA) * x[t].astype(np.float32)
    return out


def _ffill_rows(v, ok):
    """v [n], ok [n] -> the last value with ok at or before each frame (NaN before the first), and how many frames ago it was"""
    n = len(v)
    idx = np.where(ok, np.arange(n), -1)
    last = np.maximum.accumulate(idx)
    return np.where(last >= 0, v[np.maximum(last, 0)], np.nan), np.where(last >= 0, np.arange(n) - last, np.nan)


def features(d, rec, need_present):
    """d: the dict score_mb.build made for GROUP; rec: the arrays of branches.npz.
    Returns (X by level {1..4} as a dict of arrays that share rows, names by level, representative, frame, target, P)."""
    codes = rec['codes'].tolist(); names = rec['scal_names'].tolist(); col = {c: j for j, c in enumerate(names)}
    k_of = [codes.index(c) for c in GROUP]
    scal = rec['scal'][k_of]                                           # [4, n, S]
    pair = rec['pair'][:, k_of][:, :, k_of]                            # [n, 4, 4, 4]
    P = L.prep(d, list(range(len(GROUP))))
    m, n = P['m'], P['n']
    X1, R, T, Y = L.s1_rows(P, 'abc', need_present)
    n1 = L.s1_names('abc', m)
    keep = [j for j, c in enumerate(n1) if c != 'log_t']
    X1 = X1[:, keep]; n1 = [n1[j] for j in keep]
    X1[:, n1.index('age_log')] = np.minimum(X1[:, n1.index('age_log')], np.log1p(AGE_CAP))
    lab, out, t0, age = P['lab'], P['out'], P['t0'], P['age']
    opp_of_leader = age.argmax(0)
    own = R.copy()
    opp = np.where(R == 0, opp_of_leader[T], 0)                        # the leader's opponent is the longest-running dissenter
    start = np.where(R == 0, t0[opp_of_leader[T], T], t0[R, T])
    start = np.maximum(start, 1)

    # ---- level 2: the model's own scores
    obj = scal[:, :, col['obj']]
    ious = np.stack([scal[:, :, col[f'iou{j}']] for j in range(3)], -1)        # [4, n, 3]
    ch = np.nan_to_num(scal[:, :, col['chosen']], nan=0).astype(int)
    iou_ch = np.take_along_axis(ious, ch[..., None], -1)[..., 0]
    alt = np.where(np.arange(3)[None, None] == ch[..., None], -np.inf, ious)
    iou_alt = alt.max(-1)
    med = lambda x: np.stack([L.roll_med_prev(x[i], 30, np.nan) for i in range(m)])
    d_obj, d_iou = obj - med(obj), iou_ch - med(iou_ch)
    s_i = GROUP.index('S')
    kf = np.nan_to_num(scal[s_i, :, col['s_kf_score']], nan=-1.0)
    agree = rec['agree'].astype(bool)
    since = np.zeros(n); last = 0
    for t in range(n):
        since[t] = min(t - last, AGE_CAP)
        if agree[t]:
            last = t
    cols2 = {'obj': obj[own, T], 'iou_chosen': iou_ch[own, T], 'iou_alt': iou_alt[own, T], 'iou_margin': (iou_ch - iou_alt)[own, T],
             'd_obj': d_obj[own, T], 'd_iou': d_iou[own, T], 'opp_obj': obj[opp, T], 'opp_iou_chosen': iou_ch[opp, T], 'opp_iou_margin': (iou_ch - iou_alt)[opp, T],
             's_kf_score': kf[T], 's_phase': np.nan_to_num(scal[s_i, T, col['s_phase']], nan=-1.0), 'frames_since_d_s_agreed': np.log1p(since[T]),
             'd_longterm_frames': np.log1p(np.maximum(rec['drm'][T], 0).astype(float)), 'is_S': (own == s_i).astype(float),
             'is_M': (own == GROUP.index('M')).astype(float), 'is_N': (own == GROUP.index('N')).astype(float), 'is_R': (own == GROUP.index('R')).astype(float)}
    for c in ('logit_mean', 'logit_p10', 'unsure'):                    # statistics of the chosen logit map (recorded since 15:3x, before any run)
        if c in col:
            v = scal[:, :, col[c]]
            cols2[c] = v[own, T]; cols2['opp_' + c] = v[opp, T]
    X2 = np.column_stack(list(cols2.values()))

    # ---- level 3: how the two sides see each other (pair table: mask_iou, alt_iou, alt index, in_logit)
    def pr(a, b, f, tt=None):
        tt = T if tt is None else tt
        return pair[tt, a, b, f]

    def alt_score(a, b, tt=None):                                      # predicted IoU of a's rejected candidate that best matches b's mask
        tt = T if tt is None else tt
        k = pair[tt, a, b, 2]
        ok = np.isfinite(k) & (k >= 0)
        return np.where(ok, ious[a, tt, np.where(ok, k, 0).astype(int)], np.nan)

    def roll_pair(f, w):
        """rolling mean over w frames of pair[:, a, b, f] for all a, b (invalid entries skipped)"""
        x = pair[:, :, :, f].astype(np.float64).copy()
        x[(x < -1.5) | ~np.isfinite(x)] = np.nan                       # -99 = "the other mask is empty"
        out_ = np.full_like(x, np.nan)
        for a in range(m):
            for b in range(m):
                if a != b:
                    import pandas as pd
                    out_[:, a, b] = pd.Series(x[:, a, b]).rolling(w, min_periods=1).mean().to_numpy()
        return out_
    r10, r30, l30 = roll_pair(0, 10), roll_pair(0, 30), roll_pair(3, 30)
    il = lambda a, b, tt=None: np.where(pr(a, b, 3, tt) < -90, np.nan, pr(a, b, 3, tt))
    cols3 = {'x_mask_iou': pr(own, opp, 0), 'x_mask_iou_10': r10[T, own, opp], 'x_mask_iou_30': r30[T, own, opp],
             'x_opp_is_my_alt': pr(own, opp, 1), 'x_opp_is_my_alt_score': alt_score(own, opp), 'x_my_logit_in_opp': il(own, opp), 'x_my_logit_in_opp_30': l30[T, own, opp],
             'x_me_is_opp_alt': pr(opp, own, 1), 'x_me_is_opp_alt_score': alt_score(opp, own), 'x_opp_logit_in_me': il(opp, own), 'x_opp_logit_in_me_30': l30[T, opp, own],
             'x_on_opp_is_my_alt': pr(own, opp, 1, start), 'x_on_me_is_opp_alt': pr(opp, own, 1, start),
             'x_on_my_logit_in_opp': il(own, opp, start), 'x_on_opp_logit_in_me': il(opp, own, start)}
    X3 = np.column_stack(list(cols3.values()))

    # ---- level 4: appearance (mask-pooled image feature that does not depend on memory; object pointer) against three templates
    cols4 = {}
    single = ~P['multi']
    single[0] = False
    K_all, n_all = rec['scal'].shape[:2]
    absent = lambda: np.full((K_all, n_all, 1), np.nan, np.float32)    # vectors left out of a slim record: the features are missing values
    for name in ('raw', 'ptr'):
        v = (rec[name] if name in rec else absent())[k_of].astype(np.float32)   # [4, n, dim]
        first = np.nanmean(v[0, 1:6], 0) if np.isfinite(v[0, 1:6]).any() else np.full(v.shape[-1], np.nan, np.float32)
        ema = _ema_template(v[0], single)
        s_first = np.stack([_cos(v[i], first) for i in range(m)])      # [4, n]
        s_ema = np.stack([_cos(v[i], ema) for i in range(m)])
        s_pre_own = _cos(v[own, T], v[own, start - 1]); s_pre_opp = _cos(v[opp, T], v[opp, start - 1])
        cols4.update({f'{name}_first': s_first[own, T], f'{name}_first_diff': s_first[own, T] - s_first[opp, T],
                      f'{name}_ema': s_ema[own, T], f'{name}_ema_diff': s_ema[own, T] - s_ema[opp, T],
                      f'{name}_pre': s_pre_own, f'{name}_pre_diff': s_pre_own - s_pre_opp, f'{name}_me_opp': _cos(v[own, T], v[opp, T])})
    if 'ptr0' in rec and rec['ptr0'].size:                            # the object pointer of the prompted frame
        if 'ptr' in rec:
            v = rec['ptr'][k_of].astype(np.float32)
            s0 = np.stack([_cos(v[i], rec['ptr0'].astype(np.float32)) for i in range(m)])
        else:
            s0 = np.full((m, n_all), np.nan)
        cols4.update({'ptr_prompt': s0[own, T], 'ptr_prompt_diff': s0[own, T] - s0[opp, T]})
    if 'mem' in rec or 'slim_format' in rec:
        v = (rec['mem'] if 'mem' in rec else absent())[k_of].astype(np.float32)
        cols4['mem_pre'] = _cos(v[own, T], v[own, start - 1]); cols4['mem_pre_diff'] = cols4['mem_pre'] - _cos(v[opp, T], v[opp, start - 1])
    if 'A' in codes:                                                   # the last first-frame-only read-out: did it side with this candidate?
        ka = codes.index('A')
        ran = rec['scal'][ka, :, col['ran']] == 1
        abox = rec['scal'][ka, :, col['bx']:col['bx'] + 4].astype(float)
        sim = np.stack([np.where(ran, C.iou_xywh(np.nan_to_num(abox), P['B'][i]), np.nan) for i in range(m)])
        filled = [_ffill_rows(sim[i], ran) for i in range(m)]
        a_iou = np.stack([f[0] for f in filled]); a_age = filled[0][1]
        cols4.update({'anchor_iou': a_iou[own, T], 'anchor_iou_diff': a_iou[own, T] - a_iou[opp, T], 'anchor_age': a_age[T]})
    X4 = np.column_stack(list(cols4.values()))
    X = {1: X1, 2: np.column_stack([X1, X2]), 3: np.column_stack([X1, X2, X3]), 4: np.column_stack([X1, X2, X3, X4])}
    N = {1: n1, 2: n1 + list(cols2), 3: n1 + list(cols2) + list(cols3), 4: n1 + list(cols2) + list(cols3) + list(cols4)}
    return X, N, R, T, Y, P


def policy(P, pred, R, T, delta):
    """choice [n]: the leader's cluster unless another cluster's representative is predicted better by more than delta"""
    m, n = P['m'], P['n']
    ar = np.arange(n)
    rep_pred = np.full((m, n), -np.inf)
    rep_pred[R, T] = pred
    mem = rep_pred[P['lab'], ar]
    lead = mem[0]
    best = mem.argmax(0)
    switch = P['multi'] & np.isfinite(mem.max(0)) & (mem.max(0) > lead + delta)
    return np.where(switch, P['lab'][best, ar], 0)


SMALL = ['support_diff', 'is_leader_cluster', 'age_log', 'obj', 'iou_margin', 'opp_iou_margin', 'x_opp_is_my_alt', 'x_me_is_opp_alt',
         'x_my_logit_in_opp', 'x_opp_logit_in_me', 'raw_pre_diff', 'd_fill']


def small_matrix(X4, names4):
    """the twelve columns of the small linear control (LOG.md 15:57), from the level-4 matrix"""
    col = {c: j for j, c in enumerate(names4)}
    out = []
    for c in SMALL:
        out.append(X4[:, col['csize']] - X4[:, col['opp_size']] if c == 'support_diff' else X4[:, col[c]])
    return np.column_stack(out)


def policy_latch(P, pred, R, T, wait, delta):
    """"collect, then switch once": inside a disagreement episode, for every member the running mean (from the start of the
    episode) of the predicted value of its cluster minus that of the leader's cluster; once `wait` frames have been seen, the
    first time the largest running mean exceeds delta the output follows that member (its cluster's representative) until the
    episode ends. Before that, and outside episodes, the leader. Uses frames <= t only."""
    m, n = P['m'], P['n']
    ar = np.arange(n)
    rep_pred = np.full((m, n), np.nan)
    rep_pred[R, T] = pred
    mem = rep_pred[P['lab'], ar]
    adv = np.where(P['multi'][None] & np.isfinite(mem) & np.isfinite(mem[0])[None], mem - mem[0][None], 0.0)
    choice = np.zeros(n, int)
    for s, e in C.runs_of(P['multi'], L.GAP):
        run = np.cumsum(adv[:, s:e + 1], 1) / np.arange(1, e - s + 2)[None]
        for j in range(wait - 1, e - s + 1):
            k = int(run[1:, j].argmax()) + 1
            if run[k, j] > delta:
                f = np.arange(s + j, e + 1)
                choice[f] = P['lab'][k, f]
                break
    return choice
