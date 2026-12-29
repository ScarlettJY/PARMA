#!/usr/bin/env python3
"""Direction B, round 1: read the returned branch records (after check_mb.py has passed). Written before any result exists.

usage: python3 -B score_mb.py <batch.tar ...> [--meta-dir DIR] [--out results/mb1] [--workers 8]

  V sequences (LaSOT__*)          scored with the pinned scorer of the snapshot (the same per-frame split as step 1);
  training sequences              scored with the same LaSOT rule on the metadata the job was given (DIR/<key>.meta.json, pulled
                                  from the AP's inputs/ folder; GT is used here, after the run, only to score).
The three readings of the V pass (LOG.md 2026-11-19, entry "V 这一遍的三个读数"; thresholds fixed before any GPU result). All are
taken on the estimate for the 267 LaSOT sequences V was drawn from (design weights), relative to branch D of the same GPU job:
  (a) cluster-level bound of D + S + M + N + R (GT chooses the cluster): >= +2.0 points -> run the training sequences;
      +1.0 to +2.0 -> only if (b) or (c) is positive by more than one standard error; < +1.0 -> stop.
  (b) R (reads only frames on which D and S agreed) as the output, no GT; with the share of frames on which nothing was added to
      its memory and how old its newest memory frame gets.
  (c) one rule fixed in advance, no GT: follow D unless at least two of S, M, N agree with each other and not with D.
Also printed, none of it used to choose anything: every branch by itself, other bounds and rules, D against the archived DAM4SAM
(other GPU jobs: level check only), and the same tables for the training sequences by pick. The arbiter is NOT trained here.
No constant is added to any box (the main window adds the annotation offset of shared observation 23 once, at the end).
"""
import argparse, csv, io, json, sys, tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import b_common as C
import b_probe_lib as L
from b_cache import mask_stats

GROUP = ['D', 'S', 'M', 'N', 'R']                 # selection group; D first = leader and same-job reference
SUBGROUPS = {'D + S': ['D', 'S'], 'D + M': ['D', 'M'], 'D + N': ['D', 'N'], 'D + R': ['D', 'R'], 'D + S + M': ['D', 'S', 'M'], 'D + S + N': ['D', 'S', 'N'],
             'D + S + M + N': ['D', 'S', 'M', 'N'], 'D + S + M + N + R': ['D', 'S', 'M', 'N', 'R']}
ALL = 'D + S + M + N + R'
BOUND_A = f'bound cluster | {ALL}'
RULE_C = 'rule D unless 2 others agree against it | D + S + M + N'


def runs_in(path):
    """{key: (file, member)} of the multi-branch runs in a cluster batch tar, or in a folder of <key>.slim.npz files (member None)"""
    out = {}
    if Path(path).is_dir():
        return {q.name[:-len('.slim.npz')]: (str(q), None) for q in sorted(Path(path).glob('*.slim.npz'))}
    with tarfile.open(path) as outer:
        for m in outer.getmembers():
            name = Path(m.name).name
            if name.endswith('.tar.gz') and m.isfile():
                key, model, mode = name[:-7].rsplit('.', 2)
                if mode.startswith('mb_'):
                    out[key] = (path, m.name)
    return out


def read_run(path, member):
    if member is None:                                                # a file written by mb/slim_records.py
        return {'slim.npz': Path(path).read_bytes()}
    with tarfile.open(path) as outer:
        with tarfile.open(fileobj=io.BytesIO(outer.extractfile(member).read())) as inner:
            return {x.name.lstrip('./'): inner.extractfile(x).read() for x in inner.getmembers() if x.isfile()}


def build(key, files, meta, size):
    """the dict b_probe_lib.prep expects, for the branches of GROUP, from one run's records"""
    slim = 'slim.npz' in files                                        # mb/slim_records.py: mask statistics instead of mask text
    z = np.load(io.BytesIO(files['slim.npz' if slim else 'branches.npz']))
    codes = z['codes'].tolist(); names = z['scal_names'].tolist(); col = {c: j for j, c in enumerate(names)}
    scal = z['scal']
    n = scal.shape[1]
    K = len(GROUP)
    B = np.zeros((K, n, 4)); area = np.zeros((K, n)); ncomp = np.zeros((K, n)); big = np.zeros((K, n)); tight = np.zeros((K, n, 4))
    if slim:
        first = z['first_box'].tolist()
        ms, mc, m0 = z['mstat'].astype(float), z['mstat_codes'].tolist(), z['mstat0'].astype(float)
        first_mask = (m0[0], m0[1], m0[2], None, m0[3:7]) if bool(z['has_mstat0']) else None
    else:
        first = [float(v) for v in files['boxes.txt'].decode().splitlines()[0].split(',')]
        d0 = files['masks.D.txt'].decode().split('\n', 1)[0]         # the mask of the prompted frame (shared by all branches)
        first_mask = mask_stats(d0) if (d0.startswith('m') and d0 != 'm0,0,0,0,0') else None
    for j, c in enumerate(GROUP):
        k = codes.index(c)
        ran = scal[k, :, col['ran']] == 1
        B[j, ran] = scal[k, ran][:, col['bx']:col['bx'] + 4]
        B[j, 0] = first                                               # frame 0: the prompt box, as in every archived run
        if slim:
            a = ms[mc.index(c)]
            area[j, ran], ncomp[j, ran], big[j, ran], tight[j, ran] = a[ran, 0], a[ran, 1], a[ran, 2], a[ran, 3:7]
        else:
            lines = files[f'masks.{c}.txt'].decode().splitlines()
            assert len(lines) == n, (key, c)
            for t in np.flatnonzero(ran):
                area[j, t], ncomp[j, t], big[j, t], _, tight[j, t] = mask_stats(lines[t])
        if first_mask is not None:                                    # line 0 of boxes.txt is the prompt (GT) box; the mask is in the mask file
            area[j, 0], ncomp[j, 0], big[j, 0], _, tight[j, 0] = first_mask
        else:
            area[j, 0] = first[2] * first[3]; ncomp[j, 0] = 1; big[j, 0] = area[j, 0]; tight[j, 0] = first
    m2 = dict(meta); m2['groundtruth_xywh'] = C.gt_array(meta)
    if m2['dataset'] == 'LaSOT-train':
        m2['dataset'] = 'LaSOT'
    O = np.zeros((K, n)); F = np.zeros_like(B); den = None
    for j in range(K):
        O[j], F[j], den = C.frame_overlap(B[j], m2)
    E = C.empty_flags(B)
    present = O.max(0) >= 0
    present[0] = False
    return {'key': key, 'B': B, 'E': E, 'F': F, 'O': O, 'V': C.frame_value(O), 'den': float(den), 'present': present, 'size': np.array(size, float),
            'area_px': area, 'ncomp': ncomp, 'big': big, 'tight': tight, 'n': n, 'agree_logged': z['agree'], 'codes': codes}


def one(args):
    key, path, member, meta_dir = args
    files = read_run(path, member)
    if key.startswith('LaSOT_train__'):
        meta = json.loads((Path(meta_dir) / f'{key}.meta.json').read_text())
        size = json.loads((Path(meta_dir) / f'{key}.json').read_text())['image_size']
        arch, pick = None, (meta.get('selection') or {}).get('label') or 'T'       # 'T': a training sequence without a pick label (full-length runs)
    else:
        seq = C.SNAP / 'sequences' / key
        meta = json.loads((seq / 'metadata.json').read_text())
        size = json.loads((seq / 'sequence.json').read_text())['image_size']
        summ = json.loads((seq / 'summary.json').read_text())['models']
        arch, pick = {m: summ[m]['evaluation']['metrics']['success_AUC'] for m in C.ORDER}, 'V'
    d = build(key, files, meta, size)
    row = {'key': key, 'set': pick, 'frames': d['n']}
    for j, c in enumerate(GROUP):
        row[c] = float(d['V'][j].sum() / d['den'])
    for name, members in SUBGROUPS.items():
        P = L.prep(d, [GROUP.index(c) for c in members])
        b = L.bounds(P)
        row[f'bound cluster | {name}'] = b['cluster']
        row[f'bound per-frame | {name}'] = float(P['V'].max(0).sum() / P['den'])
        row[f'bound episode30 | {name}'] = b['episode30']
        row[f'rule medoid | {name}'] = b['medoid']
        if len(members) >= 3:
            row[f'rule D unless 2 others agree against it | {name}'] = L.value(P, L.follow_unless(P, 2))
    # the logged D-S agreement must be the one recomputed here from the boxes (same definition)
    A = C.agreement(d['B'][:2], d['E'][:2])[0, 1] >= C.TAU
    A &= ~(d['E'][0] & d['E'][1])
    row['agree_recomputed_differs'] = int((A[1:] != d['agree_logged'][1:].astype(bool)).sum())
    row['agree_share'] = float(d['agree_logged'][1:].mean()) if d['n'] > 1 else 0.0
    ag = d['agree_logged'].astype(bool)
    age, run_ = np.zeros(d['n']), 0                                    # frames since D and S last agreed = age of R's newest memory frame
    for t in range(1, d['n']):
        age[t] = run_
        run_ = 0 if ag[t] else run_ + 1
    row['r_frames'] = d['n'] - 1
    row['r_not_added'] = int((~ag[1:]).sum()); row['r_older_30'] = int((age > 30).sum()); row['r_older_300'] = int((age > 300).sum()); row['r_oldest'] = int(age.max())
    if arch:
        row.update({f'archived {m}': v for m, v in arch.items()})
    return row


SKIP = ('key', 'set', 'frames', 'agree_recomputed_differs', 'agree_share', 'r_frames', 'r_not_added', 'r_older_30', 'r_older_300', 'r_oldest')


def table(rows, title):
    if not rows:
        return
    lead = np.array([r['D'] for r in rows])
    print(f'\n== {title}: {len(rows)} sequences, {sum(r["frames"] for r in rows)} frames | D (same job) {lead.mean():.4f}')
    print('   value | gain over D in points (paired s.e.) | sequences better / worse by > 0.02')
    cols = [c for c in rows[0] if c not in SKIP and not c.startswith('archived')]
    for c in cols:
        if c == 'D' or any(c not in r for r in rows):
            continue
        x = np.array([r[c] for r in rows]); d = x - lead
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        print(f'   {c:52s} {x.mean():.4f} | {d.mean() * 100:+6.2f} ({se * 100:4.2f}) | {int((d > 0.02).sum())} / {int((d < -0.02).sum())}')
    if 'archived DAM4SAM' in rows[0]:
        a = np.array([r['archived DAM4SAM'] for r in rows])
        print(f'   level check against the archive (other GPU jobs): D {lead.mean():.4f} vs archived DAM4SAM {a.mean():.4f}; mean |difference| per sequence {np.abs(lead - a).mean():.4f};'
              f' sequences differing by > 0.05: {int((np.abs(lead - a) > 0.05).sum())}')
        print('   archived on these sequences: ' + '  '.join(f'{m} {np.mean([r["archived " + m] for r in rows]):.4f}' for m in C.ORDER))
    print(f'   D and S agree on {np.mean([r["agree_share"] for r in rows]):.1%} of the frames; frames where the logged agreement differs from the one recomputed from the boxes: {sum(r["agree_recomputed_differs"] for r in rows)}')
    fr = sum(r['r_frames'] for r in rows)
    print(f'   R: nothing added to its memory on {sum(r["r_not_added"] for r in rows) / fr:.1%} of the frames; its newest memory frame is older than 30 frames on {sum(r["r_older_30"] for r in rows) / fr:.1%}'
          f' of the frames, older than 300 on {sum(r["r_older_300"] for r in rows) / fr:.1%}; oldest {max(r["r_oldest"] for r in rows)} frames'
          f' ({max(rows, key=lambda r: r["r_oldest"])["key"].split("__")[1]}); sequences where it is ever older than 300 frames: {sum(1 for r in rows if r["r_older_300"])}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tars', nargs='+')
    ap.add_argument('--meta-dir', help='folder with <key>.json and <key>.meta.json of the training sequences (the AP inputs/ folder)')
    ap.add_argument('--out', default='results/mb1')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    runs = {}
    for t in a.tars:
        for key, v in runs_in(t).items():
            assert key not in runs, f'{key} is in two batch files'
            runs[key] = v
    todo = [(k, p, m, a.meta_dir) for k, (p, m) in sorted(runs.items())]
    if any(k.startswith('LaSOT_train__') for k in runs):
        assert a.meta_dir, 'training sequences need --meta-dir'
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, todo, chunksize=2))
    print('DIRECTION B, ROUND 1 -- branch records. DIAGNOSTIC: not a benchmark result. Gains are success-AUC points over D of the same GPU job.')
    vset = set(C.lasot_split()['V'])
    V = [r for r in rows if r['key'] in vset]
    table(V, 'LaSOT validation subset V')
    if V:
        g = np.array([r[BOUND_A] - r['D'] for r in V])
        se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float('nan')
        print(f'\n   plain mean over the V sequences returned: cluster-level bound of {ALL} over D = {g.mean() * 100:+.2f} points ({se * 100:.2f})')
        if len(V) == 45:
            # V over-samples hard sequences: the readings are taken on the estimate for the 267 sequences V was drawn from
            print('   estimates for the 267 LaSOT sequences V was drawn from (design weights), gain over D in points\n'
                  '   (stratified s.e. without the finite-population correction; with it -- shared convention of 2026-11-19 18:54):')
            est = {}
            for c in [c for c in V[0] if c not in SKIP + ('D',) and not c.startswith('archived')]:
                est[c] = C.design_mean_both({r['key']: r[c] - r['D'] for r in V})
                print(f'      {c:52s} {est[c][0] * 100:+6.2f} ({est[c][1] * 100:4.2f}; {est[c][2] * 100:4.2f})')
            a_, b_, c_ = est[BOUND_A], est['R'], est[RULE_C]
            pos = lambda e: e[0] > 0 and e[0] > e[2]                  # the rule as written on 2026-11-19 15:57 (corrected s.e.)
            if a_[0] * 100 >= 2.0:
                verdict = 'RUN THE TRAINING SEQUENCES (>= +2.0)'
            elif a_[0] * 100 >= 1.0:
                verdict = ('RUN THE TRAINING SEQUENCES (+1.0 to +2.0, and (b) or (c) is positive by more than one s.e.)' if (pos(b_) or pos(c_))
                           else 'STOP (+1.0 to +2.0, and neither (b) nor (c) is positive by more than one s.e.)')
            else:
                verdict = 'STOP (< +1.0)'
            print(f'\n   READING (a) own branches, cluster-level bound of {ALL} over D: {a_[0] * 100:+.2f} points ({a_[1] * 100:.2f}; {a_[2] * 100:.2f}) -> {verdict}')
            print(f'   READING (b) R as the output, no GT: {b_[0] * 100:+.2f} points over D ({b_[1] * 100:.2f}; {b_[2] * 100:.2f}); its memory statistics are in the table above')
            print(f'   READING (c) fixed rule "D unless two of S, M, N agree against it", no GT: {c_[0] * 100:+.2f} points over D ({c_[1] * 100:.2f}; {c_[2] * 100:.2f})')
            print('   (for scale, the same estimate of the cluster-level bound for the archived DAM4SAM + SAMURAI + SAM2.1 is +2.59 (0.50); their plain mean over V is +6.78)')
        else:
            print(f'   THE READINGS NEED ALL 45 SEQUENCES OF V; {len(V)} are here -> no verdict')
    for pick in 'ABC':
        table([r for r in rows if r['set'] == pick], f'LaSOT training sequences, pick {pick} (first 1,000-1,500 frames)')
    table([r for r in rows if r['set'] == 'T'], 'LaSOT training sequences without a pick label (full length)')
    table([r for r in rows if r['set'] in 'ABCT'], 'LaSOT training sequences, all returned')
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({c for r in rows for c in r})
    with open(str(out) + '-per-sequence.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, ['key', 'set', 'frames'] + [k for k in keys if k not in ('key', 'set', 'frames')])
        w.writeheader(); w.writerows(rows)
    print(f'\nper-sequence table: {out}-per-sequence.csv', file=sys.stderr)


if __name__ == '__main__':
    main()
