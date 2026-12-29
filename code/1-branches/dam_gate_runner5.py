"""DAM4SAM: split the GT memory-gate ceiling into its DRM part. DIAGNOSTIC ONLY -- never a benchmark result.
Version 5 = dam_gate_runner4 (unchanged, imported) plus two modes (main window, 2026-11-19 ~13:0x):

  dam_drm3   The verdict rule, the 3-frame delay and the state machine of dam_hs3 (dam_gate_runner.trusted('dam_oracle', ...):
             output box IoU >= 0.3 with the GT box of that frame; empty / target absent = wrong), but the gate acts on the DRM
             (DAM4SAM's long-term memory) ONLY. The recent memory is never touched: no hide / restore, n_pixels_pos is never
             changed.
               TRUST     add_to_drm goes through and is remembered (dam_gate_runner4.install_hs);
               a late "wrong" on frame v: the DRM promotions of frames v .. i are undone (dam_gate_runner4.undo_drm) and the
                         gate switches to DISTRUST;
               DISTRUST  every promotion is refused; a promotion of the current frame made before the switch is undone;
               a late "on target": back to TRUST (nothing to put back: nothing was hidden).
             DAM4SAM's "last added" marker is kept equal to the newest promotion still in the DRM, as in runner4.
             DAM4SAM drops a promoted frame from the recent memory when the promotion is consolidated (the predictor's
             preflight on the next frame). So that this mode changes the DRM only, a reference to the frame's recent-memory
             entries (merged dict and per-object slices) is kept when the promotion goes through; an undo after
             consolidation puts these same objects back (counted: undone_after_consolidation, ram_copies_put_back). The
             reference is dropped when the frame's own verdict confirms the promotion or the undo is done. Putting back is
             two dict assignments: consolidated_frame_inds and adds_in_drm are not touched, so the preflight assert holds.
  dam_nodrm  add_to_drm is always refused. No GT is read after the prompt box (frame 0, given to every tracker).
             DAM4SAM's own "last added" marker is left alone, so drm_promotions_requested counts the promotions DAM4SAM would
             make at its own pace (it waits 5 frames after a request, refused or not).
  dam_all / dam_oracle / dam_xsam / dam_hs3   pass through to dam_gate_runner4.run_any unchanged.

Per-frame log and counters as runner4: frame / good / trust / drm; drm_promotions_requested / _skipped / _undone, rollbacks,
frames_on_target (dam_nodrm: frame / drm and requested / skipped only). In both new modes a frame on which DAM4SAM asked for a
promotion has asked: true in its log line (dam_drm3: vetoed: true when the DISTRUST gate refused it); other frames have no
such key. Logging only: no tracking behaviour depends on it.
"""
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

import dam_gate_runner as G
import dam_gate_runner4 as D4

O, R = G.O, G.R
NEW = {'dam_drm3': 3, 'dam_nodrm': None}
MODES = D4.MODES + tuple(NEW)


def install_nodrm(tracker, st):
    """add_to_drm is refused on every frame; the request is counted."""
    pred = tracker.predictor

    def refused(inference_state, frame_idx, obj_id):
        st['drm_asked'] += 1
        st['drm_vetoed'] += 1
        st['asked_now'] = True                                     # per-frame log only
        return None

    pred.add_to_drm = refused


def _consolidated(state, f):
    """True when frame f's promotion has reached the DRM and its recent-memory copy is gone."""
    return f in state['output_dict']['cond_frame_outputs'] and f not in state['output_dict']['non_cond_frame_outputs']


def install_drm3(tracker, st):
    """dam_gate_runner4.install_hs plus: in TRUST, before the promotion goes through, keep references to the frame's
    recent-memory entries (merged dict and per-object slices), so that an undo after consolidation can put them back."""
    pred = tracker.predictor
    orig = pred.add_to_drm

    def gated(inference_state, frame_idx, obj_id):
        st['drm_asked'] += 1
        st['asked_now'] = True                                     # per-frame log only
        if not st['trust']:
            st['drm_vetoed'] += 1
            st['vetoed_now'] = True
            return None
        f = int(frame_idx)
        st['saved'][f] = (inference_state['output_dict']['non_cond_frame_outputs'].get(f),
                          {o: per['non_cond_frame_outputs'].get(f) for o, per in inference_state.get('output_dict_per_obj', {}).items()})
        r = orig(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id)
        st['drm'].append(f)
        return r

    pred.add_to_drm = gated


def run_dam_drm3(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    lag = NEW[mode]
    report['ORACLE_FUTURE_GT_USED'] = False
    report['GT_used_to_label_past_outputs'] = True
    (out / 'model').mkdir()
    st = {'trust': True, 'verdict': {}, 'orig': {}, 'drm': [], 'drm_asked': 0, 'drm_vetoed': 0, 'drm_undone': 0,
          'rollbacks': 0, 'passed': 0, 'undone_after_consolidation': 0, 'ram_copies_put_back': 0, 'saved': {}, 'errors': []}
    boxes, tracker = [], None
    gen = R.dam_masks(paths, gt[0], checkpoint, out / 'model', report)

    def undo(state, f):
        """Take frame f out of the DRM; if its recent-memory copy was already dropped (consolidated), put it back."""
        if f not in st['drm']:
            return False
        cons = _consolidated(state, f)
        st['undone_after_consolidation'] += int(cons)
        done = D4.undo_drm(tracker, state, f, st)
        merged, per_obj = st['saved'].pop(f, (None, {}))
        if cons:
            if merged is not None:
                state['output_dict']['non_cond_frame_outputs'][f] = merged
            for o, e in per_obj.items():
                if e is not None and o in state.get('output_dict_per_obj', {}):
                    state['output_dict_per_obj'][o]['non_cond_frame_outputs'][f] = e
            st['ram_copies_put_back'] += int(merged is not None)
        return done

    try:
        for i, mask, _ in gen:
            assert i == len(boxes)
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            b = [float(v) for v in R.mask_box(mask, True)]
            rec = {'frame': i + 1}
            if i == 0:
                boxes.append([float(v) for v in gt[0]])
                tracker = gen.gi_frame.f_locals['tracker']
                install_drm3(tracker, st)                          # promotions only in TRUST, remembered so they can be undone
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
                        if not st['verdict'][v]:                       # late "wrong": undo the promotions of v .. i, stop promoting
                            n_u = sum(int(undo(state, f)) for f in range(v, i + 1))
                            st['rollbacks'] += 1
                            rec['drm_undone'] = n_u
                            st['trust'] = False
                        else:                                          # late "on target": promote again
                            st['trust'] = True
                            st['saved'].pop(v, None)                   # v's own promotion (if any) stands: its copy is not needed
                    if not st['trust']:
                        undo(state, i)                                 # a promotion of i made before the switch
                    tracker.last_added = max(st['drm'], default=-1)
                except Exception as error:                             # the gate must never break tracking
                    if len(st['errors']) < 5:
                        st['errors'].append('drm gate: ' + repr(error))
                if st.pop('asked_now', False):                         # DAM4SAM asked for a promotion while tracking frame i
                    rec['asked'] = True
                if st.pop('vetoed_now', False):                        # ... and the gate (DISTRUST) refused it
                    rec['vetoed'] = True
                rec['trust'] = bool(st['trust'])
                rec['drm'] = len(st['drm'])
            native.write(json.dumps(rec) + '\n')
            report['frames_tracked'] = i + 1
    finally:
        gen.close()
    return boxes, {'log_saved': 'oracle-frames.jsonl', 'mode': mode, 'oracle_hindsight': lag, 'gate_iou': G.GATE_IOU,
                   'gate_acts_on': 'DRM only (recent memory untouched)', 'frames_on_target': st['passed'],
                   'rollbacks': st['rollbacks'], 'drm_promotions_requested': st['drm_asked'], 'drm_promotions_skipped': st['drm_vetoed'],
                   'drm_promotions_undone': st['drm_undone'], 'undone_after_consolidation': st['undone_after_consolidation'],
                   'ram_copies_put_back': st['ram_copies_put_back'],
                   'drm_frames_at_end': list(st['drm']), 'hook_errors': list(st['errors'])}


def run_dam_nodrm(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    report['ORACLE_FUTURE_GT_USED'] = False
    report['GT_used_to_label_past_outputs'] = False
    (out / 'model').mkdir()
    st = {'drm_asked': 0, 'drm_vetoed': 0, 'errors': []}
    boxes, tracker = [], None
    gen = R.dam_masks(paths, gt[0], checkpoint, out / 'model', report)
    try:
        for i, mask, _ in gen:
            assert i == len(boxes)
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            rec = {'frame': i + 1}
            if i == 0:
                boxes.append([float(v) for v in gt[0]])            # the prompt box: given to every tracker
                tracker = gen.gi_frame.f_locals['tracker']
                install_nodrm(tracker, st)
                report['stage'] = 'dam_gate_installed'
            else:
                boxes.append([float(v) for v in R.mask_box(mask, True)])
                if st.pop('asked_now', False):                         # DAM4SAM asked for a promotion while tracking frame i
                    rec['asked'] = True
                rec['drm'] = 0                                         # last_added is left to DAM4SAM: requested = the promotions
                                                                       # it would make at its own pace (review 2026-11-19)
            native.write(json.dumps(rec) + '\n')
            report['frames_tracked'] = i + 1
    finally:
        gen.close()
    return boxes, {'log_saved': 'oracle-frames.jsonl', 'mode': mode, 'drm_promotions_requested': st['drm_asked'],
                   'drm_promotions_skipped': st['drm_vetoed'], 'drm_frames_at_end': [], 'hook_errors': list(st['errors'])}


def run_any(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    if mode == 'dam_drm3':
        assert model == 'DAM4SAM', model
        return run_dam_drm3(model, paths, gt, mode, checkpoint, out, report, dataset, native)
    if mode == 'dam_nodrm':
        assert model == 'DAM4SAM', model
        return run_dam_nodrm(model, paths, gt, mode, checkpoint, out, report, dataset, native)
    return D4.run_any(model, paths, gt, mode, checkpoint, out, report, dataset, native)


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
            'GT_used_to_label_which_past_outputs_are_readable': mode in ('dam_oracle', 'dam_drm3') + tuple(D4.HS),
            'gate_acts_on': {'dam_drm3': 'DRM only', 'dam_nodrm': 'DRM refused on every frame'}.get(mode),
            'oracle_hindsight_frames': D4.HS.get(mode, NEW.get(mode)),
            'dam_gate_runner5_sha256': G.sha(__file__), 'dam_gate_runner4_sha256': G.sha(D4.__file__),
            'dam_gate_runner_sha256': G.sha(G.__file__), 'oracle_runner_sha256': G.sha(O.__file__)}, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
