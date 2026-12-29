"""DAM4SAM memory gate with a LATE verdict and ROLLBACK (oracle verdict).  DIAGNOSTIC ONLY -- never a benchmark result.

The DAM4SAM counterpart of hygiene_runner12.py (mem_orc_hs3): the verdict on frame f ("was the output on the target?",
IoU >= 0.3 with the GT box of frame f) only becomes available after frame f+L has been tracked (L = 3).

  dam_hs3   TRUST state: every new frame stays readable as DAM4SAM stored it, and DAM4SAM may promote it to its DRM
            (provisionally).
            A late verdict "wrong / empty / target absent" on frame f: every frame from f on is made unreadable again
            (n_pixels_pos = 0, DAM4SAM's own "target absent" marker), DRM promotions of those frames are undone, and the
            gate switches to DISTRUST: new frames are made unreadable at once and DRM promotions are skipped.
            A late verdict "on the target" on frame f: frame f is made readable again (its stored n_pixels_pos is put
            back) and the gate switches back to TRUST. A frame whose DRM promotion was undone has no stored copy left in
            the recent memory and cannot come back (counted as late_insert_copy_missing).
  dam_all / dam_oracle / dam_xsam   unchanged from dam_gate_runner.py, so every variant of a sequence can share one job.

DAM4SAM's "last added to DRM" marker is kept equal to the newest promotion that is still in the DRM, so a skipped or
undone promotion does not delay the next one (as in dam_gate_runner.py). GT labels past outputs only; the model is never
told where the target is. The delay (3 frames) is fixed in advance.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

import dam_gate_runner as G

O, R = G.O, G.R
HS = {'dam_hs3': 3}
MODES = G.MODES + tuple(HS)


def _entries(state, f):
    """The stored recent-memory copies of frame f (the merged dict and the per-object slices)."""
    out = []
    e = state['output_dict']['non_cond_frame_outputs'].get(f)
    if e is not None:
        out.append(e)
    for per in state.get('output_dict_per_obj', {}).values():
        e = per['non_cond_frame_outputs'].get(f)
        if e is not None:
            out.append(e)
    return out


def hide(state, f, st):
    ents = _entries(state, f)
    if not ents:
        return False
    if f not in st['orig']:
        st['orig'][f] = [e['n_pixels_pos'] for e in ents]
    for e in ents:
        e['n_pixels_pos'] = 0
    return True


def restore(state, f, st):
    """Make frame f readable again. Returns 'restored', 'present' (was not hidden) or 'missing' (no stored copy)."""
    if f not in st['orig']:
        return 'present' if (_entries(state, f) or f in st['drm']) else 'missing'
    ents = _entries(state, f)
    vals = st['orig'].pop(f)
    if not ents:
        return 'missing'
    for e, v in zip(ents, vals):
        e['n_pixels_pos'] = v
    return 'restored'


def undo_drm(tracker, state, f, st):
    """Take frame f out of DAM4SAM's DRM, whether or not the promotion has been consolidated yet."""
    if f not in st['drm']:
        return False
    st['drm'].remove(f)
    state['output_dict']['cond_frame_outputs'].pop(f, None)
    for per in state.get('output_dict_per_obj', {}).values():
        per['cond_frame_outputs'].pop(f, None)
    for tmp in state.get('temp_output_dict_per_obj', {}).values():
        tmp['cond_frame_outputs'].pop(f, None)
    if 'consolidated_frame_inds' in state:
        state['consolidated_frame_inds']['cond_frame_outputs'].discard(f)
    for lst in state.get('adds_in_drm_per_obj', {}).values():
        while f in lst:
            lst.remove(f)
    st['drm_undone'] += 1
    return True


def install_hs(tracker, st):
    """add_to_drm runs only in the TRUST state; every promotion that happens is remembered so it can be undone."""
    pred = tracker.predictor
    orig = pred.add_to_drm

    def gated(inference_state, frame_idx, obj_id):
        st['drm_asked'] += 1
        if not st['trust']:
            st['drm_vetoed'] += 1
            return None
        r = orig(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id)
        st['drm'].append(int(frame_idx))
        return r

    pred.add_to_drm = gated


def run_dam_hs(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    lag = HS[mode]
    report['ORACLE_FUTURE_GT_USED'] = False
    report['GT_used_to_label_past_outputs'] = True
    (out / 'model').mkdir()
    st = {'trust': True, 'verdict': {}, 'orig': {}, 'drm': [], 'drm_asked': 0, 'drm_vetoed': 0, 'drm_undone': 0,
          'hidden': 0, 'not_found': 0, 'restored': 0, 'missing': 0, 'rollbacks': 0, 'passed': 0, 'errors': []}
    boxes, tracker = [], None
    gen = R.dam_masks(paths, gt[0], checkpoint, out / 'model', report)
    try:
        for i, mask, _ in gen:
            assert i == len(boxes)
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            b = [float(v) for v in R.mask_box(mask, True)]
            rec = {'frame': i + 1}
            if i == 0:
                boxes.append([float(v) for v in gt[0]])
                tracker = gen.gi_frame.f_locals['tracker']
                install_hs(tracker, st)
                report['stage'] = 'dam_gate_installed'
            else:
                boxes.append(b)
                try:
                    state = tracker.inference_state
                    good = G.trusted('dam_oracle', b, i, gt)
                    st['verdict'][i] = good
                    st['passed'] += int(good)
                    rec['good'] = bool(good)
                    v = i - lag
                    if v >= 1 and v in st['verdict']:
                        if not st['verdict'][v]:                       # late "wrong": roll back frames v..i, stop writing
                            n_h = 0
                            for f in range(v, i + 1):
                                undo_drm(tracker, state, f, st)
                                n_h += int(hide(state, f, st))
                            st['rollbacks'] += 1
                            rec['rolled_back'] = n_h
                            st['trust'] = False
                        else:                                          # late "on target": frame v readable again
                            how = restore(state, v, st)
                            if how == 'restored':
                                st['restored'] += 1
                                rec['restored'] = v
                            elif how == 'missing':
                                st['missing'] += 1
                            st['trust'] = True
                    if not st['trust']:
                        undo_drm(tracker, state, i, st)
                        if hide(state, i, st):
                            st['hidden'] += 1
                        else:
                            st['not_found'] += 1
                    tracker.last_added = max(st['drm'], default=-1)
                except Exception as error:                             # the gate must never break tracking
                    if len(st['errors']) < 5:
                        st['errors'].append('hs gate: ' + repr(error))
                rec['trust'] = bool(st['trust'])
                rec['drm'] = len(st['drm'])
            native.write(json.dumps(rec) + '\n')
            report['frames_tracked'] = i + 1
    finally:
        gen.close()
    return boxes, {'log_saved': 'oracle-frames.jsonl', 'mode': mode, 'oracle_hindsight': lag, 'gate_iou': G.GATE_IOU,
                   'frames_on_target': st['passed'], 'rollbacks': st['rollbacks'], 'frames_hidden_on_arrival': st['hidden'],
                   'hidden_but_not_in_memory_dict': st['not_found'], 'frames_made_readable_again': st['restored'],
                   'late_insert_copy_missing': st['missing'], 'drm_promotions_requested': st['drm_asked'],
                   'drm_promotions_skipped': st['drm_vetoed'], 'drm_promotions_undone': st['drm_undone'],
                   'drm_frames_at_end': list(st['drm']), 'hook_errors': list(st['errors'])}


def run_any(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    if mode in HS:
        assert model == 'DAM4SAM', model
        return run_dam_hs(model, paths, gt, mode, checkpoint, out, report, dataset, native)
    return G.run_dam(model, paths, gt, mode, checkpoint, out, report, dataset, native)


def main():
    argv = sys.argv[1:]
    mode = argv[argv.index('--mode') + 1]
    model = argv[argv.index('--model') + 1]
    if mode not in MODES or model != 'DAM4SAM':
        print(f'Expected --model DAM4SAM and a mode from {MODES}', file=sys.stderr)
        return 64
    out = Path(argv[argv.index('--output') + 1])
    key = json.loads(Path(argv[argv.index('--metadata') + 1]).read_text())['key']
    G.REF['path'] = Path(f'{key}.other2.txt').resolve()
    if mode == 'dam_xsam' and not G.REF['path'].is_file():
        print(f'missing {G.REF["path"]}', file=sys.stderr)
        return 66
    O.MODELS = tuple(O.MODELS) + ('DAM4SAM',)
    R.verify_baseline_sources = lambda report: report.update(source_check='DAM4SAM container: verified by runner.dam_masks against dam-source-reference.json')
    O.MODES = MODES
    O.run_zoom = run_any
    code = O.main()
    if out.is_dir():
        (out / 'addon.json').write_text(json.dumps({
            'not_a_benchmark_result': True, 'mode': mode, 'GT_location_given_to_model': False,
            'GT_used_to_label_which_past_outputs_are_readable': mode in ('dam_oracle',) + tuple(HS),
            'oracle_hindsight_frames': HS.get(mode),
            'dam_gate_runner4_sha256': G.sha(__file__), 'dam_gate_runner_sha256': G.sha(G.__file__),
            'oracle_runner_sha256': G.sha(O.__file__)}, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
