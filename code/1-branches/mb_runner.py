"""Direction B: several memory branches on ONE image-encoder pass, recorded for an offline arbiter. DIAGNOSTIC -- not a
benchmark result. (dir-b-arbiter window, 2026-11-19; design in 方向B-多分支仲裁-20261119/LOG.md, entry 14:44.)

  mb_v1    DAM4SAM runs unchanged (runner.dam_masks; its boxes are the run's boxes.txt). After every tracked frame, on the
           SAME image features of that frame, further branches are decoded by calling DAM4SAM's own track_step again with a
           different memory:
             D  DAM4SAM itself (nothing is changed or added to its step; recorded only)
             S  motion branch: SAMURAI's choice among the three mask candidates (Kalman filter, weight 0.15, object-score
                threshold -1), SAMURAI's memory rule (mask memory from frames that pass its score test, object pointers
                from the true previous 15 frames, pointer distances scaled by 15 from the first frame on); own memory
             M  recent-only branch: first frame + the six most recent non-empty frames; own memory
             N  DAM4SAM with its long-term memory switched off (DAM4SAM's read rule, nothing ever promoted); own memory.
                Must equal the dam_nodrm run (dam_gate_runner5) of the same sequence on the same GPU.
             R  read-only: DAM4SAM's read rule restricted to D's stored frames on which D and S agreed (box IoU >= 0.5)
             A  read-only: first-frame memory only, every 5th frame
           No branch writes into another branch's memory, and nothing a branch produces reaches DAM4SAM's own state.
  mb_v1e   mb_v1 plus branch E ("echo"): D's decode repeated with D's own memory, without the memory encoder. E must equal D
           on every frame; used in trial jobs to show that the extra decodes are deterministic and side-effect free.
  dam_all / dam_nodrm / dam_drm3 / dam_oracle / dam_xsam / dam_hs3   pass through to dam_gate_runner5.run_any unchanged
           (same-job reference runs: dam_all for D, dam_nodrm for N).

No ground truth is read after the prompt box of frame 0 (given to every tracker). GT enters only when the results are scored.

Outputs next to boxes.txt (D's boxes):
  masks.<branch>.txt   one VOT text mask per frame at video resolution ('-' where the branch did not run)
  branches.npz         per branch and frame: scalars (MB.SCAL_NAMES), object pointer, mask-pooled image-encoder feature (before
                       memory attention), mask-pooled memory-conditioned feature (float16); per ordered pair of branches
                       MB.PAIR_NAMES; per frame whether D and S agreed and the size of D's long-term memory; the object
                       pointer of the prompted frame (ptr0)
All tensor work goes through the model's own functions; this file only decides which stored frames a branch may read
(mb_core.py) and records. The three operations without a numpy spelling are taken from torch at install time (OPS).
"""
from __future__ import annotations

import inspect, json, sys, time
from pathlib import Path

import numpy as np

import dam_gate_runner as G
import dam_gate_runner4 as D4
import dam_gate_runner5 as G5
import mb_core as MB

O, R = G.O, G.R
NEW = ('mb_v1', 'mb_v1e')
MODES = G5.MODES + NEW
CODES = {'mb_v1': ('D', 'S', 'M', 'N', 'R', 'A'), 'mb_v1e': ('D', 'S', 'M', 'N', 'R', 'A', 'E')}
TIMING_FRAMES = 200                # frames per run that are timed with a device synchronisation around every branch
ST = {}
OPS = {}


def npy(x):
    if hasattr(x, 'detach'):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


def npy_bool(x):
    if hasattr(x, 'detach'):
        return (x > 0).detach().cpu().numpy()
    return np.asarray(x) > 0


def to_float(x):
    return x.float() if hasattr(x, 'float') else np.asarray(x, np.float32)


def err(where, error):
    ST['n_errors'] = ST.get('n_errors', 0) + 1
    ST.setdefault('error_counts', {})
    ST['error_counts'][where] = ST['error_counts'].get(where, 0) + 1
    if len(ST.setdefault('errors', [])) < 8:
        ST['errors'].append(f'{where}: {error!r}')


def reset(mode):
    ST.clear()
    ST.update(active=False, cur=None, mode=mode, codes=CODES[mode], tracker=None, frames={}, errors=[], n_errors=0, error_counts={},
              S={'bank': MB.SBank(), 'sel': MB.MotionSelector()}, M=MB.MBank(1), N=MB.MBank(5), R=MB.RView(),
              sec={c: 0.0 for c in CODES[mode] if c != 'D'}, sec_n=0, sec_log=0.0, s_changed=0, s_motion=0, s_valid=0, heads_calls=0,
              chosen_mismatch=0)


# ------------------------------------------------------------------ hooks inside the model
def make_decoder_wrapper(orig):
    def wrapped(self, *args, **kwargs):
        res = orig(self, *args, **kwargs)
        if ST.get('active') and ST.get('cur') == 'S':
            ST['dec'] = res                                            # (low-res candidate logits, predicted IoUs, output tokens, object score)
        return res
    return wrapped


def s_heads(self, res):
    """DAM4SAM's _forward_sam_heads result rebuilt for the motion branch: the candidate is chosen as SAMURAI chooses it and the
    object-score threshold is SAMURAI's. Mirrors SAMURAI sam2_base.py lines 397-534 on DAM4SAM's return layout."""
    dec = ST.pop('dec', None)
    if dec is None:
        raise RuntimeError('the mask decoder outputs of this call were not captured')
    raw, ious, tokens, obj = dec
    is_obj = obj > MB.MIN_OBJ_SCORE_LOGITS
    low_multi = to_float(OPS['where'](is_obj[:, None, None], raw, MB.NO_OBJ_SCORE))
    high_multi = OPS['interp'](low_multi, int(self.image_size))
    cand = npy_bool(high_multi)[0]
    boxes = [MB.xyxy_of(cand[k]) for k in range(cand.shape[0])]
    iou_np = npy(ious)[0].reshape(-1)
    sel = ST['S']['sel']
    idx, kf_ious = sel.select(iou_np, boxes)
    low = low_multi[:, idx:idx + 1]
    high = high_multi[:, idx:idx + 1]
    tok = tokens[:, idx] if tokens.shape[1] > 1 else tokens[:, 0]
    ptr = self.obj_ptr_proj(tok)
    lam = is_obj * 1.0
    if getattr(self, 'fixed_no_obj_ptr', False):
        ptr = lam * ptr
    ptr = ptr + (1 - lam) * self.no_obj_ptr
    all_low = npy(low_multi)[0].copy()
    ST['s_frame'] = {'idx': int(idx), 'best_iou': float(iou_np[idx]), 'kf_score': None if kf_ious is None else float(kf_ious[idx]),
                     'kf_ious': None if kf_ious is None else [float(v) for v in kf_ious], 'phase': sel.phase, 'stable': int(sel.stable_frames),
                     'argmax': int(np.argmax(iou_np))}
    return (low_multi, high_multi, ious, low, high, ptr, obj, (all_low, iou_np.astype(np.float32).copy()))


def make_heads_wrapper(orig):
    sig = inspect.signature(orig)

    def wrapped(self, *args, **kwargs):
        if not ST.get('active'):
            return orig(self, *args, **kwargs)
        multi = False
        try:                                                           # reading the arguments must never break a decode
            b = sig.bind(self, *args, **kwargs); b.apply_defaults()
            ST['pix_last'] = b.arguments.get('backbone_features')
            multi = bool(b.arguments.get('multimask_output'))
            ST['heads_calls'] = ST.get('heads_calls', 0) + 1
        except Exception as error:
            err('heads bind', error)
        res = orig(self, *args, **kwargs)
        if ST.get('cur') == 'S':
            if not multi:
                raise RuntimeError('the motion branch needs the three-candidate decode')
            res = s_heads(self, res)                                   # an exception here ends this frame's S decode only
        return res
    return wrapped


def cands_of(o, s_info=None):
    """(candidate logit maps [k, s, s] float32, predicted IoUs [k], index of the chosen candidate) of one decode"""
    all_low, ious = o['all_pred_masks']
    all_low = np.asarray(all_low, np.float32)
    all_low = all_low.reshape((-1,) + all_low.shape[-2:])
    ious = np.asarray(ious, np.float32).reshape(-1)
    chosen = int(s_info['idx']) if s_info is not None else int(np.argmax(ious))
    return all_low, ious, chosen


def compact(o, cond0, n_low):
    """what a later frame needs from this decode, in the layout DAM4SAM's read code expects"""
    f = o['maskmem_features']
    ref = cond0['maskmem_features']
    if hasattr(f, 'to') and hasattr(ref, 'dtype'):
        f = f.to(ref.dtype)                                            # the predictor stores memory features in bfloat16
    return {'maskmem_features': f, 'maskmem_pos_enc': cond0['maskmem_pos_enc'], 'obj_ptr': o['obj_ptr'],
            'object_score_logits': o['object_score_logits'], 'n_pixels_pos': int(n_low)}


def video_mask(self, low):
    """the video-resolution mask the predictor would output for these low-resolution logits (same two steps as its own path)"""
    x = low
    mod = sys.modules.get(type(self).__module__)
    fill = getattr(mod, 'fill_holes_in_mask_scores', None)
    area = getattr(self, 'fill_hole_area', 0)
    if fill is not None and area and area > 0:
        x = fill(x, area)
    _, vm = self._get_orig_video_res_output(ST['tracker'].inference_state, x)
    return npy_bool(vm)[0, 0].astype(np.uint8)


def pooled(a, low, pix):
    """mean of the image-encoder features (before memory attention) and of the memory-conditioned features over the chosen
    low-resolution mask; (None, None) for an empty mask"""
    feats, sizes = a['current_vision_feats'][-1], a['feat_sizes'][-1]
    h, w = int(sizes[0]), int(sizes[1])
    m = (low > 0) * 1.0
    fy, fx = int(m.shape[-2]) // h, int(m.shape[-1]) // w
    wgt = m.reshape(1, 1, h, fy, w, fx).mean((3, 5))
    s = float(npy(wgt.sum()))
    if not s > 0:
        return None, None
    raw = (feats[:, 0, :] * wgt.reshape(h * w, 1)).sum(0) / s
    mem = None if pix is None else (pix * wgt).sum((2, 3))[0] / s
    return npy(raw).reshape(-1).astype(np.float16), (None if mem is None else npy(mem).reshape(-1).astype(np.float16))


def extra(self, orig, a, out_d):
    """the further branches of frame a['frame_idx'], decoded on the image features DAM4SAM has just used"""
    fi = int(a['frame_idx'])
    od = a['output_dict']
    d_cond, d_non = od['cond_frame_outputs'], od['non_cond_frame_outputs']
    cond0 = d_cond[0]
    if 'ptr0' not in ST:
        try:
            ST['ptr0'] = npy(cond0['obj_ptr']).reshape(-1).astype(np.float16)     # the object pointer of the prompted frame
        except Exception as error:
            ST['ptr0'] = None
            err('ptr0', error)
    kw = {k: v for k, v in a.items() if k != 'self'}
    timed = ST['sec_n'] < TIMING_FRAMES and 'sync' in OPS
    outs, pix, sinfo = {'D': out_d}, {'D': ST.pop('pix_last', None)}, None

    def call(code, output_dict, mem_enc, stride=None, **override):
        k2 = dict(kw)
        k2['output_dict'] = output_dict
        k2['run_mem_encoder'] = mem_enc
        k2.update(override)
        old = self.memory_temporal_stride_for_eval
        if timed:
            OPS['sync']()
        t0 = time.perf_counter()
        ST['cur'] = code
        ST.pop('pix_last', None)
        try:
            if stride is not None:
                self.memory_temporal_stride_for_eval = stride
            o = orig(self, **k2)
        finally:
            self.memory_temporal_stride_for_eval = old
            ST['cur'] = None
        if timed:
            OPS['sync']()
            ST['sec'][code] += time.perf_counter() - t0
        pix[code] = ST.pop('pix_last', None)
        return o

    codes = ST['codes']
    s_read = []
    if 'S' in codes:
        try:
            ST.pop('s_frame', None)
            s_read = ST['S']['bank'].selection(fi)[-(MB.NUM_MASKMEM - 1):]      # the stored frames S reads on this frame
            # num_frames=None: DAM4SAM's tracker passes "frames seen so far", which shortens the pointer window and rescales
            # the pointer distances on the first 15 frames; SAMURAI knows the video length, so neither happens there
            o = call('S', {'cond_frame_outputs': {0: cond0}, 'non_cond_frame_outputs': ST['S']['bank'].view(fi)}, True, stride=1, num_frames=None)
            sinfo = ST.pop('s_frame')
            all_low, ious, chosen = cands_of(o, sinfo)
            obj = float(npy(o['object_score_logits']).reshape(-1)[0])
            valid = MB.s_entry_valid(sinfo['best_iou'], obj, sinfo['kf_score'])
            ST['S']['bank'].add(fi, compact(o, cond0, int((all_low[chosen] > 0).sum())), valid)
            sinfo['valid'] = bool(valid)
            ST['s_valid'] += int(valid); ST['s_motion'] += int(sinfo['phase'] == 'motion'); ST['s_changed'] += int(sinfo['idx'] != sinfo['argmax'])
            outs['S'] = o
        except Exception as error:
            sinfo = None
            err('S', error)
    if 'M' in codes:
        try:
            o = call('M', {'cond_frame_outputs': {0: cond0}, 'non_cond_frame_outputs': ST['M'].view(fi)}, True, stride=1)
            all_low, ious, chosen = cands_of(o)
            ST['M'].add(fi, compact(o, cond0, int((all_low[chosen] > 0).sum())))
            outs['M'] = o
        except Exception as error:
            err('M', error)
    if 'N' in codes:
        try:                                                           # DAM4SAM's own stride and frame count: this is dam_nodrm
            o = call('N', {'cond_frame_outputs': {0: cond0}, 'non_cond_frame_outputs': ST['N'].view(fi)}, True)
            all_low, ious, chosen = cands_of(o)
            ST['N'].add(fi, compact(o, cond0, int((all_low[chosen] > 0).sum())))
            outs['N'] = o
        except Exception as error:
            err('N', error)
    if 'R' in codes:
        try:
            r_cond, r_non = ST['R'].view(fi, d_cond, d_non)
            outs['R'] = call('R', {'cond_frame_outputs': r_cond, 'non_cond_frame_outputs': r_non}, False)
        except Exception as error:
            err('R', error)
    if 'A' in codes and fi % MB.ANCHOR_EVERY == 0:
        try:
            outs['A'] = call('A', {'cond_frame_outputs': {0: cond0}, 'non_cond_frame_outputs': {}}, False)
        except Exception as error:
            err('A', error)
    if 'E' in codes:
        try:
            outs['E'] = call('E', od, False)
        except Exception as error:
            err('E', error)

    t0 = time.perf_counter()
    rec, cands = {}, {}
    for code, o in outs.items():
        try:
            all_low, ious, chosen = cands_of(o, sinfo if code == 'S' else None)
            if not np.array_equal(npy_bool(o['pred_masks'])[0, 0], all_low[chosen] > 0):
                ST['chosen_mismatch'] += 1                             # the recorded "chosen" candidate must be the mask the decode returned
            vm = video_mask(self, o['pred_masks'])
            text, rect = MB.encode_mask_fast(vm)
            raw, mem = pooled(a, o['pred_masks'], pix.get(code))
            r = {'mask': text, 'box': rect, 'obj': float(npy(o['object_score_logits']).reshape(-1)[0]), 'ious': ious, 'chosen': chosen,
                 'n_low': int((all_low[chosen] > 0).sum()), 'rects': MB.cand_rects(all_low), 'logit': MB.logit_stats(all_low[chosen]),
                 'ptr': npy(o['obj_ptr']).reshape(-1).astype(np.float16), 'raw': raw, 'mem': mem}
            if code == 'D':
                r['vm'] = vm
            if code == 'S':
                r['s'] = sinfo
            rec[code] = r
            cands[code] = (all_low, chosen)
        except Exception as error:
            err('record ' + code, error)
    agree = False
    if 'D' in rec and 'S' in rec:
        agree = MB.box_iou(rec['D']['box'], rec['S']['box']) >= MB.AGREE_IOU
    ST['R'].note(fi, agree)
    pairs = {}
    try:
        pairs = MB.pair_features(cands)
    except Exception as error:
        err('pairs', error)
    ST['frames'][fi] = {'rec': rec, 'pairs': pairs, 'agree': bool(agree), 'drm': len(d_cond) - 1,
                        'mem': {'S': s_read, 'R_n': len(ST['R'].non_cond)}}
    ST['sec_log'] += time.perf_counter() - t0
    if timed:
        ST['sec_n'] += 1


def make_track_wrapper(orig):
    sig = inspect.signature(orig)

    def wrapped(self, *args, **kwargs):
        if not ST.get('active') or ST.get('cur') is not None:
            return orig(self, *args, **kwargs)
        try:
            a = sig.bind(self, *args, **kwargs); a.apply_defaults(); a = a.arguments
            od = a['output_dict']
            plain = (a['is_init_cond_frame'] or a['point_inputs'] is not None or a['mask_inputs'] is not None
                     or not a['run_mem_encoder'] or od is None or not od.get('cond_frame_outputs') or 0 not in od['cond_frame_outputs'])
        except Exception as error:
            err('bind', error)
            return orig(self, *args, **kwargs)
        if plain:
            return orig(self, *args, **kwargs)
        ST.pop('pix_last', None)
        out = orig(self, *args, **kwargs)                              # DAM4SAM's own step; returned untouched
        try:
            extra(self, orig, a, out)
        except Exception as error:                                    # recording must never break DAM4SAM's tracking
            ST['cur'] = None
            err('extra', error)
        return out
    return wrapped


def install(tracker):
    pred = tracker.predictor
    cls = type(pred)
    if not getattr(cls.track_step, '_mb', False):
        w = make_track_wrapper(cls.track_step); w._mb = True
        cls.track_step = w
    if not getattr(cls._forward_sam_heads, '_mb', False):
        h = make_heads_wrapper(cls._forward_sam_heads); h._mb = True
        cls._forward_sam_heads = h
    dec = type(pred.sam_mask_decoder)
    if not getattr(dec.forward, '_mb', False):
        f = make_decoder_wrapper(dec.forward); f._mb = True
        dec.forward = f
    if not OPS:
        import torch
        OPS.update(where=torch.where,
                   interp=lambda x, s: torch.nn.functional.interpolate(x, size=(s, s), mode='bilinear', align_corners=False),
                   sync=(torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)))


# ------------------------------------------------------------------ the run
def run_mb(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    assert model == 'DAM4SAM' and mode in NEW, (model, mode)
    reset(mode)
    codes = ST['codes']
    K, n, NS = len(codes), len(paths), len(MB.SCAL_NAMES)
    col = {c: j for j, c in enumerate(MB.SCAL_NAMES)}
    report['ORACLE_FUTURE_GT_USED'] = False
    report['GT_used_to_label_past_outputs'] = False
    (out / 'model').mkdir()
    scal = np.full((K, n, NS), np.nan, np.float32)
    scal[:, :, col['ran']] = 0.0
    vec = {}                                                           # 'ptr' / 'raw' / 'mem' -> [K, n, dim] float16, allocated when the size is known
    pair = np.full((n, K, K, len(MB.PAIR_NAMES)), np.nan, np.float32)
    agree = np.zeros(n, bool)
    drm = np.zeros(n, np.int32)
    files = {c: (out / f'masks.{c}.txt').open('x') for c in codes}
    cnt = {'missing_frames': 0, 'd_mask_mismatch': 0, 'echo_mismatch': 0, 'ran': {c: 0 for c in codes}}
    boxes, tracker = [], None
    t_start = time.monotonic()
    gen = R.dam_masks(paths, gt[0], checkpoint, out / 'model', report)
    try:
        for i, mask, _ in gen:
            assert i == len(boxes)
            mask = (np.asarray(mask) > 0).astype(np.uint8)
            d_text, d_rect = MB.encode_mask_fast(mask)
            line = {'frame': i + 1}
            if i == 0:
                boxes.append([float(v) for v in gt[0]])               # the prompt box: given to every tracker
                tracker = gen.gi_frame.f_locals['tracker']
                install(tracker)
                ST.update(active=True, tracker=tracker)
                report['stage'] = 'mb_hooks_installed'
                for c in codes:
                    files[c].write((d_text if c == 'D' else '-') + '\n')
            else:
                boxes.append([float(v) for v in d_rect])
                fr = ST['frames'].pop(i, None)
                if fr is None:
                    cnt['missing_frames'] += 1
                    fr = {'rec': {}, 'pairs': {}, 'agree': False, 'drm': -1}
                    if i == 8 and cnt['missing_frames'] == 8:
                        raise RuntimeError('the branch hook recorded nothing in frames 1-8: ' + '; '.join(ST['errors'][:3]))
                rec = fr['rec']
                if 'D' in rec and not np.array_equal(rec['D'].pop('vm'), mask):
                    cnt['d_mask_mismatch'] += 1                        # the hook's copy of D's mask must be the mask DAM4SAM returned
                for k, c in enumerate(codes):
                    r = rec.get(c)
                    files[c].write((d_text if c == 'D' else (r['mask'] if r else '-')) + '\n')
                    if r is None:
                        continue
                    cnt['ran'][c] += 1
                    row = scal[k, i]
                    row[col['ran']] = 1.0
                    row[col['obj']] = r['obj']; row[col['chosen']] = r['chosen']; row[col['n_low']] = r['n_low']
                    for j, v in enumerate(r['ious'][:3]):
                        row[col[f'iou{j}']] = v
                    row[col['bx']:col['bx'] + 4] = d_rect if c == 'D' else r['box']
                    row[col['logit_mean']], row[col['logit_p10']], row[col['unsure']] = r['logit']
                    for j, q in enumerate(r['rects'][:3]):
                        row[col[f'c{j}x']:col[f'c{j}x'] + 4] = q
                    s = r.get('s')
                    if s:
                        row[col['s_phase']] = {'init': 0, 'warm': 1, 'motion': 2}[s['phase']]
                        row[col['s_stable']] = s['stable']; row[col['s_best_iou']] = s['best_iou']; row[col['s_valid']] = float(s['valid'])
                        if s['kf_ious'] is not None:
                            for j, v in enumerate(s['kf_ious'][:3]):
                                row[col[f's_kf{j}']] = v
                            row[col['s_kf_score']] = s['kf_score']
                        row[col['mem_n']] = len(fr.get('mem', {}).get('S', []))
                        row[col['mem_newest']] = (fr['mem']['S'][-1] if fr.get('mem', {}).get('S') else np.nan)
                    if c == 'R':
                        row[col['mem_n']] = fr.get('mem', {}).get('R_n', np.nan)
                    for name in ('ptr', 'raw', 'mem'):
                        v = r.get(name)
                        if v is None:
                            continue
                        if name not in vec:
                            vec[name] = np.full((K, n, len(v)), np.nan, np.float16)
                        vec[name][k, i] = v
                for (ca, cb), v in fr['pairs'].items():
                    pair[i, codes.index(ca), codes.index(cb)] = v
                agree[i] = fr['agree']; drm[i] = fr['drm']
                if 'E' in codes and 'E' in rec and 'D' in rec:
                    same = rec['E']['box'] == rec['D']['box'] and fr['pairs'].get(('D', 'E'), [0])[0] in (1.0, -1.0) and rec['E']['mask'] == d_text
                    cnt['echo_mismatch'] += int(not same)
                line.update(agree=bool(fr['agree']), ran=''.join(c for c in codes if c in rec))
            native.write(json.dumps(line) + '\n')
            report['frames_tracked'] = i + 1
    finally:
        gen.close()
        ST['active'] = False
        for f in files.values():
            f.close()
        np.savez_compressed(out / 'branches.npz', codes=np.array(codes), scal_names=np.array(MB.SCAL_NAMES), scal=scal,
                            pair_names=np.array(MB.PAIR_NAMES), pair=pair, agree=agree, drm=drm,
                            ptr0=(ST['ptr0'] if ST.get('ptr0') is not None else np.zeros(0, np.float16)),
                            **{name: v for name, v in vec.items()})
    tn = max(ST['sec_n'], 1)
    stale, run_ = [], 0                                                # frames since D and S last agreed, per frame
    for t in range(1, n):
        stale.append(run_)
        run_ = 0 if agree[t] else run_ + 1
    stale = np.array(stale) if stale else np.zeros(1)
    return boxes, {'log_saved': 'oracle-frames.jsonl', 'mode': mode, 'branches': list(codes), 'frames': n,
                   'frames_recorded': {c: int(v) for c, v in cnt['ran'].items()}, 'frames_without_record': cnt['missing_frames'],
                   'd_mask_differs_from_returned_mask': cnt['d_mask_mismatch'],
                   'echo_frames_differing_from_d': (cnt['echo_mismatch'] if 'E' in codes else None),
                   'chosen_candidate_is_not_the_output_mask': ST['chosen_mismatch'],
                   'frames_d_and_s_agree': int(agree.sum()), 'drm_frames_at_end': int(drm[-1]) if n > 1 else 0,
                   'r_frames_not_added_to_its_memory': int((~agree[1:]).sum()) if n > 1 else 0,
                   'r_memory_age_frames': {'mean': float(stale.mean()), 'p90': float(np.percentile(stale, 90)), 'max': int(stale.max()),
                                           'frames_older_than_30': int((stale > 30).sum()), 'frames_older_than_300': int((stale > 300).sum())},
                   's_frames_in_motion_phase': ST['s_motion'], 's_choice_differs_from_highest_predicted_iou': ST['s_changed'],
                   's_frames_usable_as_memory': ST['s_valid'], 'heads_calls': ST['heads_calls'],
                   'seconds_per_frame_by_branch_first_frames': {c: round(v / tn, 5) for c, v in ST['sec'].items()},
                   'frames_timed': ST['sec_n'], 'seconds_recording_total': round(ST['sec_log'], 2),
                   'seconds_tracking_total': round(time.monotonic() - t_start, 2),
                   'hook_error_count': ST['n_errors'], 'hook_error_counts': dict(ST['error_counts']), 'hook_errors': list(ST['errors']),
                   'agree_iou': MB.AGREE_IOU, 'anchor_every': MB.ANCHOR_EVERY,
                   'samurai_parameters': {'stable_frames_threshold': MB.STABLE_FRAMES_THRESHOLD, 'stable_ious_threshold': MB.STABLE_IOUS_THRESHOLD,
                                          'min_obj_score_logits': MB.MIN_OBJ_SCORE_LOGITS, 'kf_score_weight': MB.KF_SCORE_WEIGHT,
                                          'memory_bank_iou_threshold': MB.MEMORY_BANK_IOU_THRESHOLD,
                                          'memory_bank_obj_score_threshold': MB.MEMORY_BANK_OBJ_SCORE_THRESHOLD,
                                          'memory_bank_kf_score_threshold': MB.MEMORY_BANK_KF_SCORE_THRESHOLD}}


def run_any(model, paths, gt, mode, checkpoint, out, report, dataset, native):
    if mode in NEW:
        return run_mb(model, paths, gt, mode, checkpoint, out, report, dataset, native)
    return G5.run_any(model, paths, gt, mode, checkpoint, out, report, dataset, native)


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
            'GT_used_after_the_prompt_box': mode in ('dam_oracle', 'dam_drm3') + tuple(D4.HS),
            'branches': list(CODES.get(mode, ())),
            'mb_runner_sha256': G.sha(__file__), 'mb_core_sha256': G.sha(MB.__file__), 'dam_gate_runner5_sha256': G.sha(G5.__file__),
            'dam_gate_runner4_sha256': G.sha(D4.__file__),
            'dam_gate_runner_sha256': G.sha(G.__file__), 'oracle_runner_sha256': G.sha(O.__file__)}, indent=2) + '\n')
    return code


if __name__ == '__main__':
    sys.exit(main())
