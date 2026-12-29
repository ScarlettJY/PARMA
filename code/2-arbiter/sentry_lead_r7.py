#!/usr/bin/env python3
"""Reading 7 (written 2026-11-20 before any external data and before any arbiter was evaluated on V; LOG.md entry "reading 7"):
the version that passed the cross-validation gate, unchanged, used with the ARCHIVED SENTRY-D4S as the leader on the 45 V
sequences.

Step 1: the version runs on the DAM4SAM-led branches {D, S, M, N, R} exactly as in reading 5 -> per frame the member c it picks.
Step 2: SENTRY-led output per frame = the archived SENTRY-D4S box, replaced by c only if all three hold:
        (1) the version left D's cluster at that frame; (2) SENTRY agrees with D (box IoU >= 0.5, or both output nothing);
        (3) SENTRY does not agree with c. SENTRY has no internal signals: when it sides with D, the version's score of D's
        cluster is its score of SENTRY; when it does not, the leader's features are missing and nothing is switched.
Reported: version (SENTRY-led) - archived SENTRY-D4S per sequence, estimate for the 267 sequences, s.e. without / with the
finite-population correction; share of frames switched away from SENTRY; sequences better / worse by > 0.02; the same version
DAM4SAM-led - D (= reading 5) for comparison; and, for understanding only, the same rule with GT values as predictions.
Not a same-job pairing: the archived SENTRY run and our branches come from different jobs (on frames that are not switched the
output IS SENTRY's own box). Verdict under the revised condition: point estimate > 0 -> the check is passed.

usage: python3 -B sentry_lead_r7.py <version .pkl written by train_arbiter.py --eval-v> <arb1 trial and v batch tars ...> [--out FILE]
"""
import argparse, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'mb'))
import arbiter_feats as AF
import b_common as C
import b_probe_lib as L
import score_mb as S
import train_arbiter as TA


def archived_sentry(key, meta):
    """archived SENTRY-D4S read as mask rectangles (frame 0 = the prompt box): boxes [n,4] and per-frame values [n]"""
    a = L.load(key)
    i = C.ORDER.index('SENTRY-D4S')
    B = a['tight'][i].astype(float).copy(); B[0] = a['B'][i, 0]
    m2 = dict(meta); m2['groundtruth_xywh'] = C.gt_array(meta)
    O, _, den = C.frame_overlap(B, m2)
    return B, C.frame_value(O), den


def choose(s, policy, pred):
    """the version's member per frame on the DAM4SAM-led group (0 = D's cluster)"""
    if not len(s['R']):
        return np.zeros(s['P']['n'], int)
    if policy[0] == 'frame':
        return AF.policy(s['P'], pred, s['R'], s['T'], policy[2])
    return AF.policy_latch(s['P'], pred, s['R'], s['T'], policy[1], policy[2])


def transfer(choice, lab, Bm, Em, Bs, Es):
    """SENTRY-led member per frame: -1 = SENTRY, otherwise the index into the group (rule of the docstring)"""
    n = len(choice)
    ar = np.arange(n)
    left_d = (choice != 0) & (lab[choice, ar] != lab[0, ar])
    agree = lambda i: np.where(Es & Em[i], True, np.where(Es | Em[i], False, C.iou_xywh(Bs, Bm[i]) >= C.TAU))
    with_d = agree(0)
    Bc = Bm[choice, ar]; Ec = Em[choice, ar]
    with_c = np.where(Es & Ec, True, np.where(Es | Ec, False, C.iou_xywh(Bs, Bc) >= C.TAU))
    out = np.where(left_d & with_d & ~with_c, choice, -1)
    out[0] = -1
    return out


def one(args):
    key, path, member, version, sentry_override = args
    s = TA.one((key, path, member, None))                              # frozen code path: features, rows, targets, groups
    files = S.read_run(path, member)
    seq = C.SNAP / 'sequences' / key
    meta = json.loads((seq / 'metadata.json').read_text()); size = json.loads((seq / 'sequence.json').read_text())['image_size']
    d = S.build(key, files, meta, size)                                # D S M N R, same order as arbiter_feats.GROUP
    assert d['codes'] and list(AF.GROUP) == list(S.GROUP)
    if sentry_override is None:
        Bs, Vs, den = archived_sentry(key, meta)
    else:                                                              # tests: a stand-in leader
        Bs, Vs, den = sentry_override(d)
    assert abs(den - d['den']) < 1e-9
    Es = C.empty_flags(Bs)
    lab = s['P']['lab']
    res = {'key': key, 'sentry': float(Vs.sum() / den), 'D': float(d['V'][0].sum() / den)}
    preds = {}
    if version is not None:
        model, kind = version['model'], version['kind']
        preds['version'] = model.predict(TA.design(s, kind, s['names']).astype(np.float64)) if len(s['R']) else np.zeros(0)
    preds['GT as predictions'] = s['Y']
    for name, pred in preds.items():
        pol = version['policy'] if (version is not None and name == 'version') else ('frame', 0, 0.0)
        ch = choose(s, pol, pred)
        res[f'{name} | D-led'] = L.value(s['P'], ch)
        tr = transfer(ch, lab, d['B'], d['E'], Bs, Es)
        ar = np.arange(d['n'])
        v = np.where(tr >= 0, d['V'][np.maximum(tr, 0), ar], Vs)
        res[f'{name} | SENTRY-led'] = float(v.sum() / den)
        res[f'{name} | switched share'] = float((tr[1:] >= 0).mean())
        res[f'{name} | D-led switched share'] = float((ch[1:] != 0).mean())
    return res


def report(rows, name):
    keys = [r['key'] for r in rows]
    g7 = np.array([r[f'{name} | SENTRY-led'] - r['sentry'] for r in rows])
    g5 = np.array([r[f'{name} | D-led'] - r['D'] for r in rows])
    e7 = C.design_mean_both(dict(zip(keys, g7))) if len(rows) == 45 else (g7.mean(), g7.std(ddof=1) / np.sqrt(len(g7)), float('nan'))
    e5 = C.design_mean_both(dict(zip(keys, g5))) if len(rows) == 45 else (g5.mean(), g5.std(ddof=1) / np.sqrt(len(g5)), float('nan'))
    sw = np.mean([r[f'{name} | switched share'] for r in rows]); sw5 = np.mean([r[f'{name} | D-led switched share'] for r in rows])
    print(f'   {name}:')
    print(f'      SENTRY-led minus archived SENTRY-D4S: {e7[0] * 100:+.2f} points ({e7[1] * 100:.2f}; {e7[2] * 100:.2f}); frames switched away from SENTRY {sw:.2%};'
          f' sequences better / worse by > 0.02: {int((g7 > 0.02).sum())} / {int((g7 < -0.02).sum())}')
    print(f'      DAM4SAM-led minus D of the same job (reading 5):    {e5[0] * 100:+.2f} points ({e5[1] * 100:.2f}; {e5[2] * 100:.2f}); frames switched away from D {sw5:.2%}')
    return e7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('version'); ap.add_argument('tars', nargs='+'); ap.add_argument('--out')
    a = ap.parse_args()
    version = pickle.load(open(a.version, 'rb'))
    runs = {}
    for t in a.tars:
        runs.update({k: v for k, v in S.runs_in(t).items() if k.startswith('LaSOT__')})
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(one, [(k, p, m, version, None) for k, (p, m) in sorted(runs.items())]))
    print(f'READING 7: the version {version["kind"]} | {version["policy"]} with the archived SENTRY-D4S as the leader, on {len(rows)} V sequences.')
    print('   estimates for the 267 sequences V was drawn from (s.e. without the finite-population correction; with it). Not a same-job pairing.')
    e7 = report(rows, 'version')
    report(rows, 'GT as predictions')
    print('      (the line above uses GT: the ceiling of this transfer rule, for understanding only)')
    if len(rows) == 45:
        print(f'\n   READING 7 -> {"CHECK PASSED (point estimate > 0)" if e7[0] > 0 else "CHECK NOT PASSED (point estimate <= 0)"}')
    else:
        print(f'\n   READING 7 needs all 45 sequences of V; {len(rows)} are here -> no verdict')
    if a.out:
        json.dump(rows, open(a.out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
