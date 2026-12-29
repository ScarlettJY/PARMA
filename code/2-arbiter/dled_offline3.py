#!/usr/bin/env python3
"""dled_offline3 (11-21 18:2x): dled_offline2.py (3cb1fb4f...) with ONE change, asked for by the independent review: the per-source
convention (.per-source.txt) is now decided by the record alone -- per branch the last VALID raw box up to frame t (frame 0: the
prompt box, which every branch holds), exactly as the online selector keeps it (sl_selector.py: F[j, 0] = first; F[j, t] = B[j, t]
if valid else F[j, t - 1]). dled_offline2 took d['F'] from the scorer port, which does not carry forward on frames whose ground
truth is NaN (UAV123), so there it was not "every frame a box". The choice, the main convention (0,0,0,0) and raw_empty are
unchanged. The self-check is now: every per-source frame is a valid box; it equals the raw box wherever that is valid (these two
stop the run); the frames where it differs from the old quantity d['F'][member] are only COUNTED (per_source_vs_port_frames),
never a stop (r3, 11-21 19:0x; the r2 version a812c4ab stopped on them when the ground truth was finite). The two counts of the conventions (C14): raw_empty frames, and frames
where the boxes that enter the scorer (after its carry-forward, as the port computes it) differ.

dled_offline.py extended to records WITHOUT an online selector (11-21, user's decision 16:34: LaSOT-ext, UAV123 and NFS are
recorded with the branch process only). Read-only; no frozen file changed; prints no score. The functions that decide (the
strictly causal recomputation, choice_at, the cut, the file format) are imported unchanged from dled_offline.py (796ecf99...).

Inputs, any mix of:
  - an online run folder (out/done/<key>/: mb/result/, frames.jsonl, DONE.json or summary.json)
  - a branch-only result folder (a folder with branches.npz, masks.*.txt, boxes.txt, verification.json; or one holding result/
    or mb/result/ with those) -- the key is read from verification.json
  - a batch tar or a slim folder, anything score_mb.runs_in reads (every run in it)
Choice per frame:
  - online member (frames.jsonl) when it is there and --causal-only is not given (checks as in dled_offline.py);
  - otherwise the strictly causal recomputation: frames >= 5 from the whole record with the frozen path, frames 1-4 from the
    record cut after frame t (dled_offline.choice_at). With --causal-only on an online run, 'member' is still read and the
    frames where it differs from the recomputation are reported (that is the equivalence check).
Outputs and self-checks: as dled_offline.py (<key>.txt main convention, .per-source.txt, .raw.txt, .raw_empty.txt, .src.txt).
Meta: LaSOT training keys from --meta-dir (or the online run's mb/ folder); every other key from the snapshot.
usage: python3 -B dled_offline3.py <version.pkl> --out <folder> [--meta-dir DIR] [--causal-only] <input> [<input> ...]
"""
import argparse, hashlib, io, json, pickle, sys, tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'mb'))
import arbiter_feats as AF
import b_common as C
import dled_offline as DO
import score_mb as S
import sentry_lead_r7 as R7
import slim_records as SR
import train_arbiter as TA

DO_SHA = '796ecf998cbca50aa51b2a5f9d187fa5bb1fbf2ca16c685fad7236a0d58c0fa9'


def conventions(B, E, F_port, ch, meta):
    """the two conventions for member choice ch, and the self-check (no ground truth is used except for counting)
    B [m, n, 4] raw boxes, E [m, n] empty flags, F_port [m, n, 4] the scorer port's per-branch carry (score_mb.build's d['F'])"""
    import b_common as C
    ar = np.arange(len(ch))
    F = carry_per_source(B, E)[ch, ar]; Braw = B[ch, ar]; Eraw = E[ch, ar]
    main_ = np.where(Eraw[:, None], 0.0, Braw); main_[0] = Braw[0]
    m2 = dict(meta); m2['groundtruth_xywh'] = C.gt_array(meta)
    if m2['dataset'] == 'LaSOT-train':
        m2['dataset'] = 'LaSOT'
    valid_F = np.isfinite(F).all(1) & (F[:, 2] > 0) & (F[:, 3] > 0)
    gt_finite = bool(np.isfinite(m2['groundtruth_xywh']).all())
    chk = {'per_source_invalid_frames': int((~valid_F).sum()),
           'per_source_vs_raw_where_raw_valid': int((~(F[~Eraw] == Braw[~Eraw]).all(1)).sum()),
           'gt_has_nan_frames': not gt_finite,
           'per_source_vs_port_frames': int((~(F == F_port[ch, ar]).all(1)).sum())}
    # r3 (11-21 19:0x, second review N1): only the first two conditions stop; the comparison with the port's quantity is COUNTED
    # in every case (frame 0 of the port is the snapshot's ground truth row 0, ours the record's prompt box; a branch chosen before
    # its first valid box), never a stop
    chk['rescore_max_frame_diff'] = 0.0 if (chk['per_source_invalid_frames'] == 0 and chk['per_source_vs_raw_where_raw_valid'] == 0) else 1.0
    _, F2, _ = C.frame_overlap(main_, m2); _, F1, _ = C.frame_overlap(F, m2)
    chk['frames_effective_box_differs'] = int((~np.isclose(F2, F1, equal_nan=True).all(1)).sum())
    chk['raw_empty_frames'] = int(Eraw[1:].sum())
    return F, main_, Braw, Eraw, chk


def carry_per_source(B, E):
    """[m, n, 4] raw boxes, [m, n] empty flags -> per branch the last valid raw box up to t (frame 0 = the prompt box)"""
    F = np.array(B, float, copy=True)
    for t in range(1, F.shape[1]):
        bad = E[:, t]
        F[bad, t] = F[bad, t - 1]
    return F
VERSIONS = {'2c83ffb684429cdada7246668c4f7efc01ba616b3a2f4d2becf5d4e1173d322f': '350 version (arb-look1-version.pkl)',
            '3c71582852b52b48589e8b504ad0a5f7c63cb1bcd59c849f6910f931827f5fb2': 'full version (full-version-1120.pkl)'}


def meta_for(key, meta_dir):
    if key.startswith('LaSOT_train__'):
        assert meta_dir, f'{key}: a LaSOT training key needs --meta-dir'
        return (json.loads((Path(meta_dir) / f'{key}.meta.json').read_text()), json.loads((Path(meta_dir) / f'{key}.json').read_text())['image_size'],
                str(meta_dir))
    seq = C.SNAP / 'sequences' / key
    return json.loads((seq / 'metadata.json').read_text()), json.loads((seq / 'sequence.json').read_text())['image_size'], None


def inputs(paths, meta_dir, tmp):
    """-> list of (key, path, member, meta_dir, frames.jsonl or None)"""
    out = []
    for i, x in enumerate(paths):
        x = Path(x)
        if x.is_dir() and (x / 'mb' / 'result' / 'branches.npz').is_file():          # online run folder
            j = x / 'DONE.json' if (x / 'DONE.json').is_file() else x / 'summary.json'
            key = json.loads(j.read_text())['key'] if j.is_file() else json.loads((x / 'mb' / 'result' / 'verification.json').read_text())['key']
            sub = Path(tmp) / f'{i}'; sub.mkdir()
            p, m = DO.pack(x / 'mb' / 'result', key, sub)
            md = meta_dir or (str(x / 'mb') if key.startswith('LaSOT_train__') else None)
            out.append((key, p, m, md, x / 'frames.jsonl' if (x / 'frames.jsonl').is_file() else None))
            continue
        res = next((r for r in (x, x / 'result', x / 'mb' / 'result') if x.is_dir() and (r / 'branches.npz').is_file()), None)
        if res is not None:                                                         # branch-only result folder
            key = json.loads((res / 'verification.json').read_text())['key']
            sub = Path(tmp) / f'{i}'; sub.mkdir()
            p, m = DO.pack(res, key, sub)
            out.append((key, p, m, meta_dir, None))
            continue
        for key, (p, m) in sorted(S.runs_in(str(x)).items()):                      # batch tar / slim folder
            out.append((key, p, m, meta_dir, None))
    keys = [o[0] for o in out]
    assert len(keys) == len(set(keys)), 'a key appears twice among the inputs: give each run its own --out'
    return out


def process(key, path, member, meta_dir, frames_jsonl, version, out, causal_only):
    meta, size, md = meta_for(key, meta_dir)
    s = TA.one((key, path, member, md))
    files = S.read_run(path, member)
    d = S.build(key, files, meta, size)
    n = d['n']; ar = np.arange(n)
    pred = version['model'].predict(TA.design(s, version['kind'], s['names']).astype(np.float64)) if len(s['R']) else np.zeros(0)
    ch_whole = R7.choose(s, tuple(version['policy']), pred)
    arrays = SR.slim(files, 'f16') if 'branches.npz' in files else {k: v for k, v in np.load(io.BytesIO(files['slim.npz'])).items()}
    buf = io.BytesIO(); np.savez(buf, **arrays)                        # check: the array path gives the frozen path's feature rows
    fs = {'slim.npz': buf.getvalue()}
    Xs, _, Rs, Ts, _, _ = AF.features(S.build(key, fs, meta, size), AF.load_records(fs), need_present=False)
    assert np.array_equal(Xs[4].astype(np.float32), s['X'], equal_nan=True) and np.array_equal(Rs, s['R']) and np.array_equal(Ts, s['T']), key
    ch_causal = ch_whole.copy()
    for t in range(1, min(DO.EARLY, n - 1) + 1):
        ch_causal[t] = DO.choice_at(key, arrays, meta, size, t, version)
    res = {'key': key, 'n': int(n), 'whole_vs_causal_frames': [int(t) for t in np.flatnonzero(ch_whole != ch_causal)],
           'online_vs_whole_frames_1_4': None, 'online_vs_whole_frames_5_on': None, 'online_vs_causal_frames': None}
    ch, res['problem'], res['source_of_choice'] = ch_causal, False, 'recomputed (strictly causal)'
    if frames_jsonl is not None:
        rows = [json.loads(l) for l in Path(frames_jsonl).read_text().splitlines() if l.strip()]
        assert len(rows) == n and [r['frame'] for r in rows] == list(range(n)), (key, len(rows), n)
        ch_online = np.array([int(r['member']) for r in rows])
        dw = np.flatnonzero(ch_online != ch_whole)
        res['online_vs_whole_frames_1_4'] = [int(t) for t in dw if t <= DO.EARLY]
        res['online_vs_whole_frames_5_on'] = [int(t) for t in dw if t > DO.EARLY]
        res['online_vs_causal_frames'] = [int(t) for t in np.flatnonzero(ch_online != ch_causal)]
        if causal_only:
            res['problem'] = bool(res['online_vs_causal_frames'])       # the equivalence check: the recomputation must equal 'member'
        else:
            ch, res['source_of_choice'] = ch_online, 'online frames.jsonl (member)'
            res['problem'] = bool(res['online_vs_whole_frames_5_on'])
    F, main_, Braw, Eraw, chk = conventions(d['B'], d['E'], d['F'], ch, meta)
    src = np.array(AF.GROUP)[ch]
    res.update(chk)
    res['switched_from_D'] = float((ch[1:] != 0).mean()) if n > 1 else 0.0
    if not res['problem'] and res['rescore_max_frame_diff'] == 0.0:
        p = Path(out) / 'dam4sam-led'; p.mkdir(parents=True, exist_ok=True)
        for suffix, text in (('.txt', DO.fmt(main_)), ('.per-source.txt', DO.fmt(F)), ('.raw.txt', DO.fmt(Braw)),
                             ('.raw_empty.txt', ''.join(f'{int(x)}\n' for x in Eraw)), ('.src.txt', ''.join(f'{x}\n' for x in src))):
            with open(p / f'{key}{suffix}', 'x') as f:
                f.write(text)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('version'); ap.add_argument('inputs', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--meta-dir'); ap.add_argument('--causal-only', action='store_true')
    a = ap.parse_args()
    assert hashlib.sha256((HERE / 'dled_offline.py').read_bytes()).hexdigest() == DO_SHA, 'dled_offline.py changed'
    vsha = hashlib.sha256(Path(a.version).read_bytes()).hexdigest()
    assert vsha in VERSIONS, 'not one of the two frozen versions'
    version = pickle.load(open(a.version, 'rb'))
    assert version['kind'] == 'level 4' and tuple(version['policy']) == ('frame', 0, 0.05)
    print(f'version: {VERSIONS[vsha]}')
    with tempfile.TemporaryDirectory() as tmp:
        results = [process(*x, version, a.out, a.causal_only) for x in inputs(a.inputs, a.meta_dir, tmp)]
    cnt = lambda x: '-' if x is None else f'{len(x)} {x[:10]}'
    for r in results:
        print(f"{r['key']}: {r['n']} frames; choice: {r['source_of_choice']}; online member vs whole-record recompute, frames 1-4: "
              f"{cnt(r['online_vs_whole_frames_1_4'])}, frames >= 5: {cnt(r['online_vs_whole_frames_5_on'])}; online member vs strictly causal "
              f"recompute: {cnt(r['online_vs_causal_frames'])}; whole vs causal: {r['whole_vs_causal_frames']}; re-score diff {r['rescore_max_frame_diff']}; "
              f"raw-empty frames {r['raw_empty_frames']}; frames where the boxes entering the scorer differ between the two conventions {r['frames_effective_box_differs']}; "
              f"per-source self-check {'OK' if r['rescore_max_frame_diff'] == 0 else 'FAILED'} (ground truth with NaN frames: {r['gt_has_nan_frames']}; per-source vs the port's carry: {r['per_source_vs_port_frames']} frames); "
              f"switched away from D {r['switched_from_D']:.2%}")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / 'dled_offline3.json', 'x') as f:
        json.dump({'version_sha256': vsha, 'causal_only': a.causal_only, 'runs': results}, f, indent=1)
    bad = [r['key'] for r in results if r['problem'] or r['rescore_max_frame_diff'] != 0.0]
    print('ALL RUNS OK' if not bad else f'PROBLEM in {bad} (no box file written for them)')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
