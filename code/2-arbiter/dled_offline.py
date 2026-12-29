#!/usr/bin/env python3
"""The DAM4SAM-led system of one ONLINE run, rebuilt from the run's own branch records (agreed with the coordinating session
11-21 16:0x; read-only, no frozen file changed, no score printed).

Per frame t the member the version picks with D as the leader (0-4 = D, S, M, N, R):
  used    the online selector's own decision, field 'member' of frames.jsonl (strictly causal by construction);
  checks  (1) the frozen offline path on the whole record (train_arbiter.one, sentry_lead_r7.choose): frames where it differs
          from 'member', reported separately for frames 1-4 and frames >= 5. Frames >= 5 must agree, otherwise the run is a
          PROBLEM and no file is written; on frames 1-4 the four *_first features of the whole record read later frames, so a
          difference there is possible and the online decision is used.
          (2) a strictly causal recomputation (frames 1-4 from the record cut after frame t, as causality_probe.py cuts it;
          frames >= 5 as (1)): frames where it differs from 'member' (expected 0; reported).
  Without frames.jsonl (not for an online run) the causal recomputation is used.

Written per run, into <out>/dam4sam-led/:
  <key>.txt            MAIN convention (registered): the picked member's raw box; 0,0,0,0 where it is empty (raw_empty), which
                       the pinned scorer carries forward itself; line 0 = prompt box
  <key>.per-source.txt explanatory convention: the picked member's own last valid box where it outputs nothing (every frame a box)
  <key>.raw.txt        the picked member's raw box as recorded
  <key>.raw_empty.txt  1 where the picked member's branch has ran != 1 on that frame or its box is not valid (w or h <= 0 or not
                       finite) -- d['E'][member, t]; NOT the raw_empty field of frames.jsonl (that one is the SENTRY-led source)
  <key>.src.txt        D / S / M / N / R
Self-checks (counts only): the scorer on <key>.per-source.txt reproduces the per-frame values of the picked members exactly;
frames on which the two conventions give a different value.
Any dataset of the snapshot (LaSOT, LaSOT_ext, UAV123, NFS) and LaSOT training sequences (meta from the run's mb/ folder).
usage: python3 -B dled_offline.py <version.pkl> --out <folder> <run folder> [<run folder> ...]
       a run folder is out/done/<key>/ of an online job (mb/result/, frames.jsonl, mb/<key>.meta.json, mb/<key>.json)
"""
import argparse, hashlib, io, json, pickle, sys, tarfile, tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'mb'))
import arbiter_feats as AF
import b_common as C
import score_mb as S
import sentry_lead_r7 as R7
import slim_records as SR
import train_arbiter as TA

VERSION_SHA = '2c83ffb684429cdada7246668c4f7efc01ba616b3a2f4d2becf5d4e1173d322f'
EARLY = 4                                                              # frames 1..4: the *_first templates of the whole record read later frames


def pack(result, key, folder):
    """the batch-tar layout score_mb.read_run reads (outer tar holding <key>.DAM4SAM.mb_v1.tar.gz)"""
    inner = io.BytesIO()
    with tarfile.open(fileobj=inner, mode='w:gz') as t:
        for p in sorted(Path(result).rglob('*')):
            if p.is_file():
                t.add(p, arcname='./' + str(p.relative_to(result)))
    name = f'{key}.DAM4SAM.mb_v1.tar.gz'
    outer = Path(folder) / 'batch.tar'
    with tarfile.open(outer, 'w') as t:
        info = tarfile.TarInfo(name); info.size = inner.getbuffer().nbytes
        inner.seek(0); t.addfile(info, inner)
    return str(outer), name


def meta_of(key, run):
    if key.startswith('LaSOT_train__'):
        meta = json.loads((run / 'mb' / f'{key}.meta.json').read_text()); size = json.loads((run / 'mb' / f'{key}.json').read_text())['image_size']
        return meta, size, str(run / 'mb')
    seq = C.SNAP / 'sequences' / key
    return json.loads((seq / 'metadata.json').read_text()), json.loads((seq / 'sequence.json').read_text())['image_size'], None


def cut_arrays(full, n):
    out = {}
    for k, v in full.items():
        if k in ('scal', 'mstat', 'ptr_q', 'raw_q', 'mem_q', 'ptr_s', 'raw_s', 'mem_s', 'ptr', 'raw', 'mem'):
            v = v[:, :n]
        elif k in ('pair', 'agree', 'drm'):
            v = v[:n]
        out[k] = v
    return out


def choice_at(key, arrays, meta, size, t, version):
    """the version's member on frame t from the record cut after frame t (nothing later is there)"""
    n = t + 1
    buf = io.BytesIO(); np.savez(buf, **cut_arrays(arrays, n))
    files = {'slim.npz': buf.getvalue()}
    m = dict(meta)
    for k in ('groundtruth_xywh', 'visible', 'full_occlusion', 'out_of_view'):
        if k in m and m[k] is not None:
            m[k] = m[k][:n]
    m['frame_count'] = n
    if m.get('dataset') == 'LaSOT-train':
        m['dataset'] = 'LaSOT'
    d = S.build(key, files, m, size)
    X, N, R, T, _, P = AF.features(d, AF.load_records(files), need_present=False)
    if not P['multi'][t]:
        return 0
    level = int(version['kind'][-1])
    rows = np.flatnonzero(T == t)
    pred = np.zeros(len(T))
    pred[rows] = version['model'].predict(X[4].astype(np.float32)[rows][:, :len(N[level])].astype(np.float64))
    return int(AF.policy(P, pred, R, T, version['policy'][2])[t])


def fmt(B):
    return ''.join(','.join(f'{v:.10g}' for v in b) + '\n' for b in B)


def one(run, version, out):
    run = Path(run)
    key = json.loads((run / 'DONE.json').read_text())['key'] if (run / 'DONE.json').is_file() else json.loads((run / 'summary.json').read_text())['key']
    meta, size, meta_dir = meta_of(key, run)
    with tempfile.TemporaryDirectory() as tmp:
        path, member = pack(run / 'mb' / 'result', key, tmp)
        s = TA.one((key, path, member, meta_dir))
        files = S.read_run(path, member)
    d = S.build(key, files, meta, size)
    n = d['n']; ar = np.arange(n)
    pred = version['model'].predict(TA.design(s, version['kind'], s['names']).astype(np.float64)) if len(s['R']) else np.zeros(0)
    ch_whole = R7.choose(s, tuple(version['policy']), pred)
    arrays = SR.slim(files, 'f16')                                     # the same record as arrays (vectors unchanged, float16)
    buf = io.BytesIO(); np.savez(buf, **arrays)                        # check: the array path gives the frozen path's feature rows
    fs = {'slim.npz': buf.getvalue()}
    Xs, _, Rs, Ts, _, _ = AF.features(S.build(key, fs, meta, size), AF.load_records(fs), need_present=False)
    assert np.array_equal(Xs[4].astype(np.float32), s['X'], equal_nan=True) and np.array_equal(Rs, s['R']) and np.array_equal(Ts, s['T']), key
    ch_causal = ch_whole.copy()
    for t in range(1, min(EARLY, n - 1) + 1):
        ch_causal[t] = choice_at(key, arrays, meta, size, t, version)
    res = {'key': key, 'n': int(n), 'whole_vs_causal_frames': [int(t) for t in np.flatnonzero(ch_whole != ch_causal)]}
    fj = run / 'frames.jsonl'
    if fj.is_file():                                                   # the online decision is the one used; the recomputations only check it
        rows = [json.loads(l) for l in fj.read_text().splitlines() if l.strip()]
        ch_online = np.zeros(n, int)
        assert len(rows) == n and [r['frame'] for r in rows] == list(range(n)), (key, len(rows), n)
        for r in rows:
            ch_online[r['frame']] = int(r['member'])
        dw = np.flatnonzero(ch_online != ch_whole)
        res['online_vs_whole_frames_1_4'] = [int(t) for t in dw if t <= EARLY]
        res['online_vs_whole_frames_5_on'] = [int(t) for t in dw if t > EARLY]
        res['online_vs_causal_frames'] = [int(t) for t in np.flatnonzero(ch_online != ch_causal)]
        res['source_of_choice'] = 'online frames.jsonl (member)'
        ch = ch_online
        res['problem'] = bool(res['online_vs_whole_frames_5_on'])        # frames >= 5 must agree; frames 1-4 may differ (the online one is used)
    else:
        res['online_vs_whole_frames_1_4'] = res['online_vs_whole_frames_5_on'] = res['online_vs_causal_frames'] = None
        res['source_of_choice'] = 'recomputed (causal)'
        ch = ch_causal
        res['problem'] = False
    F = d['F'][ch, ar]; Braw = d['B'][ch, ar]; Eraw = d['E'][ch, ar]     # E: ran != 1 on that frame, or w / h <= 0, or not finite
    src = np.array(AF.GROUP)[ch]
    main_ = np.where(Eraw[:, None], 0.0, Braw)                          # main convention (registered): an empty frame is 0,0,0,0, the scorer carries forward
    main_[0] = Braw[0]                                                 # frame 0: the prompt box
    m2 = dict(meta); m2['groundtruth_xywh'] = C.gt_array(meta)
    if m2['dataset'] == 'LaSOT-train':
        m2['dataset'] = 'LaSOT'
    O1, _, _ = C.frame_overlap(F, m2)                                  # the explanatory convention: carry-forward per source
    res['rescore_max_frame_diff'] = float(np.abs(C.frame_value(O1) - d['V'][ch, ar]).max())
    O2, F2, _ = C.frame_overlap(main_, m2)
    res['frames_conventions_differ'] = int((np.abs(C.frame_value(O2) - C.frame_value(O1)) > 0).sum())
    res['frames_effective_box_differs'] = int((~np.isclose(F2, F, equal_nan=True).all(1)).sum())
    res['raw_empty_frames'] = int(Eraw[1:].sum())
    res['switched_from_D'] = float((ch[1:] != 0).mean()) if n > 1 else 0.0
    if not res['problem'] and res['rescore_max_frame_diff'] == 0.0:
        p = Path(out) / 'dam4sam-led'; p.mkdir(parents=True, exist_ok=True)
        for suffix, text in (('.txt', fmt(main_)), ('.per-source.txt', fmt(F)), ('.raw.txt', fmt(Braw)),
                             ('.raw_empty.txt', ''.join(f'{int(x)}\n' for x in Eraw)), ('.src.txt', ''.join(f'{x}\n' for x in src))):
            with open(p / f'{key}{suffix}', 'x') as f:
                f.write(text)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('version'); ap.add_argument('runs', nargs='+'); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    assert hashlib.sha256(Path(a.version).read_bytes()).hexdigest() == VERSION_SHA, 'not the fixed version'
    version = pickle.load(open(a.version, 'rb'))
    assert version['kind'] == 'level 4' and tuple(version['policy']) == ('frame', 0, 0.05)
    results = [one(r, version, a.out) for r in a.runs]
    for r in results:
        cnt = lambda x: '-' if x is None else f'{len(x)} {x[:10]}'
        print(f"{r['key']}: {r['n']} frames; choice from {r['source_of_choice']}; online vs whole-record recompute differ on frames 1-4: "
              f"{cnt(r['online_vs_whole_frames_1_4'])}, frames >= 5: {cnt(r['online_vs_whole_frames_5_on'])} (must be 0); online vs causal "
              f"recompute: {cnt(r['online_vs_causal_frames'])}; whole vs causal recompute: {r['whole_vs_causal_frames']}; "
              f"re-score diff {r['rescore_max_frame_diff']}; raw-empty frames {r['raw_empty_frames']}; frames where the two conventions "
              f"give a different value {r['frames_conventions_differ']} (effective box differs on {r['frames_effective_box_differs']}); "
              f"switched away from D {r['switched_from_D']:.2%}")
    with open(Path(a.out) / 'dled_offline.json', 'x') as f:
        json.dump(results, f, indent=1)
    bad = [r['key'] for r in results if r['problem'] or r['rescore_max_frame_diff'] != 0.0]
    print('ALL RUNS OK' if not bad else f'PROBLEM in {bad} (no box file written for them)')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
