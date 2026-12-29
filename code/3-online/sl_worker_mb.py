#!/usr/bin/env python3
"""DAM4SAM multi-branch worker of the online SENTRY-led tracker: mb_runner.py (mode mb_v1, unchanged) run one frame at a time.

launch.py and mb_runner.main() are used as for a recording run (same arguments, same hooks, same output files: boxes.txt,
masks.<branch>.txt, branches.npz). The only thing replaced is the generator runner.dam_masks: the replacement calls the
original for one frame when the controller says "go" and hands the frame on to mb_runner.run_mb untouched. When run_mb comes
back for the next frame it has stored the previous frame's record in its arrays; the replacement reads those rows (and the
mask lines run_mb has just written) from run_mb's local variables and sends them to the controller. Nothing is passed INTO
the tracker: the worker never learns what the selector decided or what SENTRY produced.

environment: SL_FD_IN / SL_FD_OUT (pipes to the controller), SL_MB_CODE (folder of launch.py, mb_runner.py, ...), DAM4SAM_DIR
arguments:   those of mb_runner.py (--manifest K.json --metadata K.meta.json --model DAM4SAM --mode mb_v1 --output result)
"""
import os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ['SL_MB_CODE'])

import sl_ipc  # noqa: E402
import launch  # noqa: E402  (unchanged: takes the DAM4SAM source from DAM4SAM_DIR, imports mb_runner)

MBR = launch.mb_runner
R = MBR.R
CH = sl_ipc.Channel(os.environ['SL_FD_IN'], os.environ['SL_FD_OUT'])
ORIGINAL = R.dam_masks


def record_of(loc, i, sec, sec_rec):
    """frame i as run_mb has just stored it (loc: run_mb's local variables)"""
    import torch
    assert loc['i'] == i, (loc['i'], i)
    codes = list(loc['codes'])
    rec = loc['rec'] if i > 0 else {}
    masks = {c: (loc['d_text'] if c == 'D' else (rec[c]['mask'] if c in rec else '-')) for c in codes}
    msg = {'frame': i, 'masks': masks, 'agree': bool(loc['agree'][i]), 'drm': int(loc['drm'][i]), 'sec': sec, 'sec_record': sec_rec,
           'hook_errors': int(MBR.ST.get('n_errors', 0)), 'gpu_allocated': torch.cuda.memory_allocated(),
           'gpu_peak_allocated': torch.cuda.max_memory_allocated(), 'gpu_peak_reserved': torch.cuda.max_memory_reserved()}
    arrays = {'scal': loc['scal'][:, i].copy(), 'pair': loc['pair'][i].copy()}
    for name, v in loc['vec'].items():
        arrays['vec_' + name] = v[:, i].copy()
    if i == 0:
        msg.update(codes=codes, scal_names=list(MBR.MB.SCAL_NAMES), pair_names=list(MBR.MB.PAIR_NAMES))
    if MBR.ST.get('ptr0') is not None:
        arrays['ptr0'] = MBR.ST['ptr0']
    return msg, arrays


def stepped(paths, box, checkpoint, out, report):
    import torch
    inner = ORIGINAL(paths, box, checkpoint, out, report)
    tracker = None                                                     # run_mb takes the tracker from this generator's local variables
    k, sec, t_back = 0, 0.0, 0.0
    try:
        while True:
            if k > 0:                                                  # run_mb has finished frame k - 1 and asked for the next one
                CH.send(*record_of(sys._getframe(1).f_locals, k - 1, sec, time.perf_counter() - t_back))
            msg, _ = CH.recv()
            if 'go' not in msg:
                break
            t0 = time.perf_counter()
            i, mask, details = next(inner)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            assert i == msg['go'] == k, (i, msg, k)
            if k == 0:
                tracker = inner.gi_frame.f_locals['tracker']
            t_back = time.perf_counter()
            yield i, mask, details
            k += 1
    finally:
        inner.close()
        del tracker


def main():
    argv = sys.argv[1:]
    assert argv[argv.index('--model') + 1] == 'DAM4SAM' and argv[argv.index('--mode') + 1] == 'mb_v1'
    R.dam_masks = stepped
    code = 1
    try:
        code = MBR.main()
    finally:
        try:
            CH.send({'exit': code})
        except OSError:
            pass
    return code


if __name__ == '__main__':
    sys.exit(main())
