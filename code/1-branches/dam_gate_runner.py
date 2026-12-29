"""Memory-hygiene diagnostic for DAM4SAM (full frame). DIAGNOSTIC ONLY -- never a benchmark result.

Same question as hygiene_runner.py, asked of the strongest memory policy among the baselines. DAM4SAM already skips
frames it considers "target absent" when it picks recent-memory frames and object pointers, and it only promotes a frame
to its distractor-resolving memory (DRM) under its own conditions. The gate here adds one more condition to both:

  dam_all     no gate. Control -- the unchanged archived path (runner.dam_masks); must reproduce the archived DAM4SAM run.
  dam_oracle  a frame is readable later only if its output was on the target (IoU >= 0.3 with the GT box of that frame).
              ORACLE: GT labels past outputs as trustworthy or not; the model is never told where the target is.
  dam_xsam    a frame is readable later only if its output overlaps (box IoU >= 0.3) the box a second tracker with a
              different memory policy -- the archived SAMURAI run -- gave for the same frame. No GT.

How: a frame that fails the gate is marked the way DAM4SAM marks "target absent" (n_pixels_pos = 0 on its stored output),
and a DRM promotion of such a frame is skipped. Tracking code, weights and prompts are untouched; values fixed in advance.
"""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np

import oracle_runner as O

R = O.R
MODES = ('dam_all', 'dam_oracle', 'dam_xsam')
GATE_IOU = 0.3
REF = {'boxes': None, 'path': None}


def load_boxes(path, n):
    rows = [[float(v) for v in line.replace('\t', ',').split(',')] for line in Path(path).read_text().splitlines() if line.strip()]
    assert len(rows) == n, (len(rows), n)
    return [b if (len(b) == 4 and b[2] > 0 and b[3] > 0) else None for b in rows]


def trusted(mode, box, i, gt):
    if mode == 'dam_all':
        return True
    if not (box[2] > 0 and box[3] > 0):
        return False
    ref = gt if mode == 'dam_oracle' else REF['boxes']
    r = ref[i] if i < len(ref) else None
    return r is not None and O.box_iou(box, r) >= GATE_IOU


def install(tracker, mode, gt, st):
    """Wrap the predictor's add_to_drm on this tracker instance: a promotion of an untrusted frame is skipped."""
    pred = tracker.predictor
    orig = pred.add_to_drm

    def gated(inference_state, frame_idx, obj_id):
        st['drm_asked'] += 1
        try:
            _, vm = pred._get_orig_video_res_output(inference_state, pred.curr_out['pred_masks'])
            m = vm[0, 0] > 0.0
            m = (m.detach().cpu().numpy() if hasattr(m, 'detach') else np.asarray(m)).astype(np.uint8)
            ok = trusted(mode, [float(v) for v in R.mask_box(m, True)], int(frame_idx), gt)
        except Exception as error:                      # the gate must never break tracking
            if len(st['errors']) < 5:
                st['errors'].append('drm gate: ' + repr(error))
            ok = True
        if ok:
            return orig(inference_state=inference_state, frame_idx=frame_idx, obj_id=obj_id)
        st['drm_vetoed'] += 1
        st['veto'] = int(frame_idx)
        return None

    pred.add_to_drm = gated


def run_dam(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    assert model == 'DAM4SAM' and mode in MODES, (model, mode)
    if mode == 'dam_xsam':
        REF['boxes'] = load_boxes(REF['path'], len(paths))
    report['ORACLE_FUTURE_GT_USED'] = False
    report['GT_used_to_label_past_outputs'] = mode == 'dam_oracle'
    (out / 'model').mkdir()
    st = {'veto': None, 'prev_last_added': -1, 'drm_asked': 0, 'drm_vetoed': 0, 'hidden': 0, 'not_found': 0, 'passed': 0, 'errors': []}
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
                if mode != 'dam_all':
                    tracker = gen.gi_frame.f_locals['tracker']      # the tracker object the archived generator built
                    install(tracker, mode, gt, st)
                    st['prev_last_added'] = tracker.last_added
                    report['stage'] = 'dam_gate_installed'
            else:
                boxes.append(b)
                if mode != 'dam_all':
                    ok = trusted(mode, b, i, gt)
                    rec['ok'] = bool(ok)
                    if ok:
                        st['passed'] += 1
                    else:
                        state = tracker.inference_state
                        od = state['output_dict']['non_cond_frame_outputs']
                        if i in od:
                            od[i]['n_pixels_pos'] = 0               # DAM4SAM's own marker for "target absent on this frame"
                            st['hidden'] += 1
                        else:
                            st['not_found'] += 1
                        for per in state.get('output_dict_per_obj', {}).values():
                            if i in per['non_cond_frame_outputs']:
                                per['non_cond_frame_outputs'][i]['n_pixels_pos'] = 0
                    if st['veto'] == i:                              # DAM4SAM had already noted this frame as "last added"
                        tracker.last_added = st['prev_last_added']
                        rec['drm_vetoed'] = True
                    st['prev_last_added'] = tracker.last_added
                    rec['drm'] = len(tracker.inference_state['output_dict']['cond_frame_outputs'])
            native.write(json.dumps(rec) + '\n')
            report['frames_tracked'] = i + 1
    finally:
        gen.close()
    return boxes, {'log_saved': 'oracle-frames.jsonl', 'mode': mode, 'gate_iou': GATE_IOU, 'frames_passed_gate': st['passed'],
                   'frames_hidden_from_memory': st['hidden'], 'hidden_but_not_in_memory_dict': st['not_found'],
                   'drm_promotions_requested': st['drm_asked'], 'drm_promotions_skipped': st['drm_vetoed'], 'hook_errors': list(st['errors'])}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    argv = sys.argv[1:]
    mode = argv[argv.index('--mode') + 1]
    model = argv[argv.index('--model') + 1]
    if mode not in MODES or model != 'DAM4SAM':
        print(f'Expected --model DAM4SAM and a mode from {MODES}', file=sys.stderr)
        return 64
    out = Path(argv[argv.index('--output') + 1])
    key = json.loads(Path(argv[argv.index('--metadata') + 1]).read_text())['key']
    REF['path'] = Path(f'{key}.other2.txt').resolve()
    if mode == 'dam_xsam' and not REF['path'].is_file():
        print(f'missing {REF["path"]}', file=sys.stderr)
        return 66
    O.MODELS = tuple(O.MODELS) + ('DAM4SAM',)
    # oracle_runner checks the multi-baseline container's source record, which the DAM4SAM container does not have;
    # runner.dam_masks itself verifies /opt/DAM4SAM against dam-source-reference.json, as in the archived runs.
    R.verify_baseline_sources = lambda report: report.update(source_check='DAM4SAM container: verified by runner.dam_masks against dam-source-reference.json')
    O.MODES = MODES
    O.run_zoom = run_dam
    code = O.main()
    if out.is_dir():
        (out / 'addon.json').write_text(json.dumps({
            'not_a_benchmark_result': True, 'mode': mode, 'GT_location_given_to_model': False,
            'GT_used_to_label_which_past_outputs_are_readable': mode == 'dam_oracle',
            'second_track': 'archived full-frame SAMURAI boxes (init box only, no GT)' if mode == 'dam_xsam' else None,
            'dam_gate_runner_sha256': sha(__file__), 'oracle_runner_sha256': sha(O.__file__)}, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
