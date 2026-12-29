#!/usr/bin/env python3
"""SENTRY-D4S worker of the online SENTRY-led tracker: the baseline wrapper (runner.py, unchanged) run one frame at a time.

runner.main() is called as for a baseline run (same arguments, same inference_mode / autocast block, same output files). The
only thing replaced is the generator runner.sentry_masks: the replacement calls the original for one frame when the controller
says "go", reports that frame's mask, and hands the frame on to runner.main() untouched. Nothing is passed INTO the tracker:
the worker never learns what the selector decided or what the other worker produced.

environment: SL_FD_IN / SL_FD_OUT (pipes to the controller), SL_RUNNER_DIR (folder of runner.py and mask_io.py)
arguments:   those of runner.py (--manifest K.json --model SENTRY-D4S --output result)
"""
import os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, os.environ['SL_RUNNER_DIR'])

import sl_ipc  # noqa: E402
import runner as R  # noqa: E402
from mask_io import encode_mask  # noqa: E402

CH = sl_ipc.Channel(os.environ['SL_FD_IN'], os.environ['SL_FD_OUT'])
ORIGINAL = R.sentry_masks


def stepped(paths, box, checkpoint, out, report, dataset):
    import torch
    inner = ORIGINAL(paths, box, checkpoint, out, report, dataset)
    try:
        while True:
            msg, _ = CH.recv()
            if 'go' not in msg:
                break
            t0 = time.perf_counter()
            i, mask, details = next(inner)
            torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            assert i == msg['go'], (i, msg)
            CH.send({'frame': i, 'mask': encode_mask((mask > 0).astype('uint8')), 'source': details.get('source'), 'sec': sec,
                     'gpu_allocated': torch.cuda.memory_allocated(), 'gpu_peak_allocated': torch.cuda.max_memory_allocated(),
                     'gpu_peak_reserved': torch.cuda.max_memory_reserved()})
            yield i, mask, details
    finally:
        inner.close()


def main():
    assert sys.argv[sys.argv.index('--model') + 1] == 'SENTRY-D4S'
    R.sentry_masks = stepped
    code = 1
    try:
        code = R.main()
    finally:
        try:
            CH.send({'exit': code})
        except OSError:
            pass
    return code


if __name__ == '__main__':
    sys.exit(main())
