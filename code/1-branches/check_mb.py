#!/usr/bin/env python3
"""Check the returned results of direction B, round 1, before anything is read off them. No ground truth is used here.

usage: python3 -B check_mb.py <batch.tar ...> [--trial] [--plan <tag>-plan.json] [--reference-dir DIR] [--budget-hours 20]

Every run (one <key>.DAM4SAM.<mode>.tar.gz inside a batch.tar):
  - exit code 0, status verified, every frame tracked, boxes.txt complete;
  - the code that ran is the code that was tested (sha256 of mb_runner.py / mb_core.py next to this script, and of the shared
    runner files pinned in make_mb_batches.py);
  - mb runs: no hook error, a record for every frame, the hook's copy of D's mask equals the mask DAM4SAM returned on every frame,
    the candidate recorded as "chosen" is the mask the decode returned, every branch recorded on the frames it should run on,
    array shapes, D's rows equal boxes.txt, every recorded box equals the rectangle of its mask line.
--trial additionally, for every sequence that has the reference runs and mb_v1e in the same batch file (= the same GPU job):
  - D is untouched: boxes.txt of mb_v1e equals boxes.txt of dam_all byte for byte;
  - branch N (own memory, no long-term memory) gives the boxes of the dam_nodrm run on every frame: the way branches keep
    their own memory is right on the real model;
  - the echo branch equals D (the same mask on every frame; a mask IoU >= 0.999 everywhere is reported as "numerically equal");
  - measured seconds per frame, per branch (first frames, device-synchronised) and overall; with --plan the projected GPU hours
    of the V part and the first training part against the budget.
--reference-dir DIR  (the main window's Fable探索-20261118/results/hygrun/by-batch): the dam_all / dam_nodrm runs of this job
    against the earlier runs of the same sequence in DIR/batch.DAM4SAM.*/ (other GPU jobs). Identical boxes are expected on the
    same GPU model; a difference on the same GPU model is reported as a problem, on another model as a note.
Exit status 0 only if no check failed.
"""
import argparse, hashlib, io, json, sys, tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = 'DAM4SAM'
SHARED = {'dam_gate_runner5_sha256': '61e3f31268c61405550edc8532fb3cbd3068b70ac1ef0be7c68fa1e5a01cf6cd',
          'dam_gate_runner4_sha256': 'c7790996eab71b03b4212581fb523189bbb90f1d83ce10af92510753d20d5da6',
          'dam_gate_runner_sha256': '7a430de789051bbfb9574a0764dc0d25b0ae4ef1dadd3f0162773f5f13c0219d',
          'oracle_runner_sha256': 'e020c4237c4f01bdd22961d6b3ef95df8959704cddca452a256733be2d4eede3'}
ANCHOR_EVERY = 5
DIM = 256


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_batch(path):
    """{(key, mode): {name: bytes}} of one batch.tar"""
    runs = {}
    with tarfile.open(path) as outer:
        for m in outer.getmembers():
            name = Path(m.name).name
            if not name.endswith('.tar.gz') or not m.isfile():
                continue
            key, model, mode = name[:-len('.tar.gz')].rsplit('.', 2)
            assert model == MODEL, name
            with tarfile.open(fileobj=io.BytesIO(outer.extractfile(m).read())) as inner:
                files = {}
                for x in inner.getmembers():
                    if x.isfile():
                        files[x.name.lstrip('./')] = inner.extractfile(x).read()
            runs[(key, mode)] = files
    return runs


def check_run(key, mode, files, own, problems, dim=DIM):
    """appends (key, mode, text) to problems; returns a small summary dict"""
    bad = lambda text: problems.append((key, mode, text))
    info = {'key': key, 'mode': mode}
    if files.get('job-exit-code.txt', b'?').strip() != b'0':
        bad(f"exit code {files.get('job-exit-code.txt', b'missing').strip().decode()}")
    if 'verification.json' not in files:
        bad('no verification.json')
        return info
    ver = json.loads(files['verification.json'])
    n = int(ver.get('frame_count', -1))
    info.update(n=n, seconds=ver.get('elapsed_seconds'), gpu=(ver.get('runtime') or {}).get('gpu'), host=ver.get('hostname'))
    if ver.get('status') != 'verified':
        bad(f"status {ver.get('status')!r}: {str(ver.get('error'))[:200]}")
        return info
    if ver.get('frames_tracked') != n:
        bad(f"frames tracked {ver.get('frames_tracked')} of {n}")
    boxes = files.get('boxes.txt', b'').decode().splitlines()
    if len(boxes) != n:
        bad(f'boxes.txt has {len(boxes)} lines, {n} expected')
    info['boxes'] = files.get('boxes.txt')
    addon = json.loads(files.get('addon.json', b'{}'))
    for name, want in {**SHARED, **own}.items():
        if addon.get(name) != want:
            bad(f'{name} is {str(addon.get(name))[:16]}, expected {want[:16]}')
    if ver.get('ORACLE_FUTURE_GT_USED') or ver.get('GT_used_to_label_past_outputs'):
        bad('the run says it used ground truth')
    det = ver.get('oracle') or {}
    info['det'] = det
    if not mode.startswith('mb_'):
        return info
    codes = det.get('branches') or []
    want_codes = ['D', 'S', 'M', 'N', 'R', 'A'] + (['E'] if mode == 'mb_v1e' else [])
    if codes != want_codes:
        bad(f'branches {codes}, expected {want_codes}')
        return info
    if det.get('hook_error_count', -1) != 0:
        bad(f"{det.get('hook_error_count')} hook errors {det.get('hook_error_counts')}: {det.get('hook_errors')}")
    if det.get('frames_without_record', -1) != 0:
        bad(f"{det.get('frames_without_record')} frames without a record")
    if det.get('chosen_candidate_is_not_the_output_mask', -1) != 0:
        bad(f"the candidate recorded as chosen is not the output mask on {det.get('chosen_candidate_is_not_the_output_mask')} branch-frames")
    if det.get('d_mask_differs_from_returned_mask', -1) != 0:
        bad(f"the hook's copy of D's mask differs from the returned mask on {det.get('d_mask_differs_from_returned_mask')} frames")
    want_n = {c: (n - 1) // ANCHOR_EVERY if c == 'A' else n - 1 for c in codes}
    if det.get('frames_recorded') != want_n:
        bad(f"frames recorded {det.get('frames_recorded')}, expected {want_n}")
    if 'branches.npz' not in files:
        bad('no branches.npz')
        return info
    z = np.load(io.BytesIO(files['branches.npz']))
    arr = {k: z[k] for k in z.files}
    info['arr'] = arr
    K = len(codes)
    names = arr['scal_names'].tolist()
    col = {c: j for j, c in enumerate(names)}
    if arr['codes'].tolist() != codes or arr['scal'].shape != (K, n, len(names)) or arr['pair'].shape[:3] != (n, K, K) or arr['agree'].shape != (n,):
        bad(f"array shapes: scal {arr['scal'].shape}, pair {arr['pair'].shape}, agree {arr['agree'].shape}")
        return info
    for name in ('ptr', 'raw', 'mem'):
        if name not in arr or arr[name].shape != (K, n, dim):
            bad(f"{name}: {arr[name].shape if name in arr else 'missing'}, expected {(K, n, dim)}")
    scal = arr['scal']
    ran = scal[:, :, col['ran']] == 1
    for k, c in enumerate(codes):
        if int(ran[k].sum()) != want_n[c] or ran[k, 0]:
            bad(f'{c}: ran on {int(ran[k].sum())} frames, expected {want_n[c]}')
        lines = files.get(f'masks.{c}.txt', b'').decode().splitlines()
        if len(lines) != n:
            bad(f'masks.{c}.txt has {len(lines)} lines')
            continue
        wrong_marker = sum(1 for t in range(1, n) if (lines[t] != '-') != bool(ran[k, t]))
        if wrong_marker:
            bad(f'masks.{c}.txt: {wrong_marker} lines do not match the "ran" flags')
        mism = 0
        for t in np.flatnonzero(ran[k]):
            if lines[t] == '-':
                continue
            rect = [int(v) for v in lines[t][1:].split(',')[:4]]
            if rect != scal[k, t, col['bx']:col['bx'] + 4].astype(int).tolist():
                mism += 1
        if mism:
            bad(f'{c}: the recorded box differs from the rectangle of the mask on {mism} frames')
        core = scal[k][ran[k]][:, [col['obj'], col['iou0'], col['iou1'], col['iou2'], col['chosen'], col['n_low']]]
        if not np.isfinite(core).all():
            bad(f'{c}: non-finite values in the scalar table')
        if 'ptr' in arr and not np.isfinite(arr['ptr'][k][ran[k]].astype(np.float32)).all():
            bad(f'{c}: non-finite object pointers')
    if len(boxes) == n and n > 1:
        b = np.array([[float(v) for v in l.split(',')] for l in boxes[1:]])
        if not np.array_equal(b, scal[0, 1:, col['bx']:col['bx'] + 4].astype(np.float64)):
            bad("D's rows in the table differ from boxes.txt")
    sidx = codes.index('S')
    nidx = codes.index('N')
    info['n_boxes'] = scal[nidx, 1:, col['bx']:col['bx'] + 4].astype(np.float64)
    info['n_ran'] = ran[nidx, 1:]
    info['r_age'] = det.get('r_memory_age_frames') or {}
    info.update(agree_share=float(arr['agree'][1:].mean()) if n > 1 else 0.0,
                s_motion=det.get('s_frames_in_motion_phase'), s_changed=det.get('s_choice_differs_from_highest_predicted_iou'),
                s_valid=det.get('s_frames_usable_as_memory'), drm=det.get('drm_frames_at_end'),
                empty={c: int((scal[k, 1:, col['n_low']] == 0).sum()) for k, c in enumerate(codes)},
                sec_branch=det.get('seconds_per_frame_by_branch_first_frames'), sec_rec=det.get('seconds_recording_total'),
                s_nonempty_valid_share=float((scal[sidx, 1:, col['s_valid']] == 1).mean()) if n > 1 else 0.0)
    if mode == 'mb_v1e':
        e = codes.index('E')
        iou = arr['pair'][1:, 0, e, 0]
        info.update(echo_strict=det.get('echo_frames_differing_from_d'), echo_min_iou=float(np.where(iou < 0, 1.0, iou).min()) if n > 1 else 1.0,
                    echo_frames_below=int((np.where(iou < 0, 1.0, iou) < 0.999).sum()))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tars', nargs='+')
    ap.add_argument('--trial', action='store_true')
    ap.add_argument('--plan')
    ap.add_argument('--budget-hours', type=float, default=20.0)
    ap.add_argument('--reference-dir', help='folder with batch.DAM4SAM.*/<key>.DAM4SAM.<mode>.tar.gz of earlier runs (other GPU jobs)')
    ap.add_argument('--code-dir', default=str(HERE), help='where the tested mb_runner.py / mb_core.py are')
    ap.add_argument('--dim', type=int, default=DIM, help='length of the recorded vectors (256 for SAM2.1-L; the local tests use a smaller fake)')
    a = ap.parse_args()
    own = {'mb_runner_sha256': sha(Path(a.code_dir) / 'mb_runner.py'), 'mb_core_sha256': sha(Path(a.code_dir) / 'mb_core.py')}
    problems, infos = [], {}
    for t in a.tars:
        for (key, mode), files in load_batch(t).items():
            if (key, mode) in infos:
                problems.append((key, mode, f'present in more than one batch file ({Path(t).name})'))
                continue
            infos[(key, mode)] = check_run(key, mode, files, own, problems, a.dim)
            infos[(key, mode)]['tar'] = Path(t).name
    mb = [v for (k, m), v in infos.items() if m.startswith('mb_') and 'arr' in v]
    print(f'{len(infos)} runs in {len(a.tars)} batch files: {sum(1 for k in infos if k[1].startswith("mb_"))} multi-branch, {sum(1 for k in infos if not k[1].startswith("mb_"))} reference')
    frames = sum(v.get('n', 0) for v in mb)
    if mb:
        sec = sum(v['seconds'] or 0 for v in mb)
        print(f'multi-branch runs: {frames} frames, {sec / 3600:.2f} GPU hours wall time of the runs, {sec / max(frames, 1):.4f} s per frame overall (model start-up and unpacking included)')
        print(f'   D and S agree on {np.mean([v["agree_share"] for v in mb]):.1%} of the frames (mean over runs); S: {sum(v["s_changed"] or 0 for v in mb)} frames where the motion choice differs from the highest predicted IoU;'
              f' usable-as-memory share {np.mean([v["s_nonempty_valid_share"] for v in mb]):.1%}; GPUs: {sorted({str(v.get("gpu")) for v in mb})}')
        ages = [v['r_age'] for v in mb if v.get('r_age')]
        if ages:
            print(f'   consensus read-out R: frames not added to its memory {1 - np.mean([v["agree_share"] for v in mb]):.1%} (mean over runs); its newest memory frame is older than 30 frames on'
                  f' {sum(a_["frames_older_than_30"] for a_ in ages) / max(frames, 1):.1%} of all frames, older than 300 on {sum(a_["frames_older_than_300"] for a_ in ages) / max(frames, 1):.1%}; oldest {max(a_["max"] for a_ in ages)} frames')
    if a.plan:
        plan = json.loads(Path(a.plan).read_text())
        want = {(k, m) for p in plan['parts'].values() for k in p['keys'] for m in p['modes']}
        have = set(infos)
        parts_here = [p for p, v in plan['parts'].items() if any((k, m) in have for k in v['keys'] for m in v['modes'])]
        for p in parts_here:
            miss = [(k, m) for k in plan['parts'][p]['keys'] for m in plan['parts'][p]['modes'] if (k, m) not in have]
            print(f'   plan part {p}: {len(plan["parts"][p]["keys"]) * len(plan["parts"][p]["modes"]) - len(miss)} of {len(plan["parts"][p]["keys"]) * len(plan["parts"][p]["modes"])} runs present')
            for k, m in miss:
                problems.append((k, m, f'missing from the returned files (plan part {p})'))
        for k, m in sorted(have - want):
            problems.append((k, m, 'not in the plan'))
        for f, h in plan['own_files'].items():
            if f in ('mb_runner.py', 'mb_core.py') and own[f.replace('.py', '_sha256')] != h:
                problems.append(('-', '-', f'{f} here is not the file the plan was made with'))
    if a.trial:
        pairs = sorted({k for k, m in infos if m == 'mb_v1e'} & {k for k, m in infos if m == 'dam_all'})
        if not pairs:
            problems.append(('-', '-', 'no sequence has both dam_all and mb_v1e'))
        for k in pairs:
            ref, run = infos[(k, 'dam_all')], infos[(k, 'mb_v1e')]
            same = ref.get('boxes') is not None and ref.get('boxes') == run.get('boxes')
            if not same:
                problems.append((k, 'mb_v1e', "D is NOT untouched: its boxes differ from the unchanged DAM4SAM run of the same job"))
            if ref.get('tar') != run.get('tar'):
                problems.append((k, 'mb_v1e', 'the dam_all reference run is in a different batch file (not the same GPU job)'))
            nd = infos.get((k, 'dam_nodrm'))
            n_same = None
            if nd is None or nd.get('boxes') is None:
                problems.append((k, 'mb_v1e', 'no dam_nodrm run of this sequence to compare branch N with'))
            elif 'n_boxes' in run:
                want = np.array([[float(v) for v in l.split(',')] for l in nd['boxes'].decode().splitlines()[1:]])
                n_same = bool(run['n_ran'].all() and want.shape == run['n_boxes'].shape and np.array_equal(want, run['n_boxes']))
                if not n_same:
                    diff = int((np.abs(want - run['n_boxes']).max(1) > 0).sum()) if want.shape == run['n_boxes'].shape else -1
                    problems.append((k, 'mb_v1e', f'branch N differs from the dam_nodrm run of the same job on {diff} frames'))
                if nd.get('tar') != run.get('tar'):
                    problems.append((k, 'mb_v1e', 'the dam_nodrm reference run is in a different batch file (not the same GPU job)'))
            if 'echo_min_iou' in run:
                if run['echo_frames_below'] > 0:
                    problems.append((k, 'mb_v1e', f"the echo branch differs from D on {run['echo_frames_below']} frames (lowest mask IoU {run['echo_min_iou']:.4f})"))
                print(f'   {k}: D equals dam_all: {same} | N equals dam_nodrm: {n_same} | echo branch: {run["echo_strict"]} frames not bit-identical, lowest mask IoU {run["echo_min_iou"]:.4f}'
                      f' | {ref["n"]} frames; seconds per frame: dam_all {ref["seconds"] / ref["n"]:.4f}, mb_v1e {run["seconds"] / run["n"]:.4f} (GPU {run.get("gpu")})')
                sb = run.get('sec_branch') or {}
                print('      per branch on the first frames (device-synchronised): ' + ', '.join(f'{c} {v:.4f}' for c, v in sb.items())
                      + f' | recording {run["sec_rec"] / max(run["n"] - 1, 1):.4f} per frame')
        if a.reference_dir:
            import glob
            for (k, m), cur in sorted(infos.items()):
                if m not in ('dam_all', 'dam_nodrm') or cur.get('boxes') is None:
                    continue
                olds = sorted(glob.glob(str(Path(a.reference_dir) / 'batch.DAM4SAM.*' / f'{k}.DAM4SAM.{m}.tar.gz')))
                if not olds:
                    print(f'   {k} {m}: no earlier run under {a.reference_dir}')
                for o in olds:
                    with tarfile.open(o) as t:
                        mem = {x.name.lstrip('./'): x for x in t.getmembers() if x.isfile()}
                        ob = t.extractfile(mem['boxes.txt']).read()
                        ogpu = (json.loads(t.extractfile(mem['verification.json']).read()).get('runtime') or {}).get('gpu')
                    eq = ob == cur['boxes']
                    where = Path(o).parent.name
                    print(f'   {k} {m}: boxes {"IDENTICAL to" if eq else "DIFFERENT from"} the earlier run in {where} (GPU then {ogpu}, now {cur.get("gpu")})')
                    if not eq and ogpu == cur.get('gpu'):
                        problems.append((k, m, f'boxes differ from the earlier run in {where} although the GPU model is the same ({ogpu})'))
        v = [infos[(k, 'mb_v1e')] for k in pairs if infos[(k, 'mb_v1e')].get('seconds')]
        if v:
            e_cost = np.mean([(x.get('sec_branch') or {}).get('E', 0.0) for x in v])
            spf = sum(x['seconds'] for x in v) / sum(x['n'] for x in v) - e_cost
            print(f'   measured for mb_v1 (mb_v1e minus the echo branch): {spf:.4f} s per frame')
            if a.plan:
                plan = json.loads(Path(a.plan).read_text())
                used = sum(x['seconds'] or 0 for x in infos.values()) / 3600
                hv = plan['parts']['v']['frames'] * spf / 3600; h1 = plan['parts']['train1']['frames'] * spf / 3600; h2 = plan['parts']['train2']['frames'] * spf / 3600
                print(f'   projected: trial used {used:.2f} h; V part {hv:.1f} h; first training part {h1:.1f} h; together {used + hv + h1:.1f} h against a budget of {a.budget_hours:.0f} h'
                      f' -> {"FITS" if used + hv + h1 <= a.budget_hours else "DOES NOT FIT: shrink the first training part (--train1-picks A)"}; second training part would add {h2:.1f} h')
    if problems:
        print(f'\n{len(problems)} PROBLEM(S):')
        for k, m, text in problems[:60]:
            print(f'   {k} {m}: {text}')
        return 1
    print('\nALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
