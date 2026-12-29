#!/usr/bin/env python3
"""Starts mb_runner.py (unchanged) outside a container.

The only thing this file adds: runner.dam_masks copies the DAM4SAM source from the fixed path /opt/DAM4SAM into the run's
output folder (and then checks every file of that copy against dam-source-reference.json). If /opt/DAM4SAM does not exist on
this machine, the copy is taken from the folder named by the environment variable DAM4SAM_DIR instead. The copy, the hash check
of every source file, the model, the arguments and all outputs stay exactly as in mb_runner.py; nothing else is changed.
If /opt/DAM4SAM exists, it is used as before and DAM4SAM_DIR is ignored.

usage (same arguments as mb_runner.py):
  DAM4SAM_DIR=/path/to/DAM4SAM python -u -B launch.py --manifest K.json --metadata K.meta.json --model DAM4SAM --mode mb_v1 --output result
"""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

FIXED = '/opt/DAM4SAM'
_copytree = shutil.copytree


def _copytree_with_source_folder(src, dst, *args, **kwargs):
    if str(src) == FIXED and not Path(FIXED).exists():
        alt = os.environ.get('DAM4SAM_DIR', '')
        if not alt or not Path(alt).is_dir():
            raise FileNotFoundError(f'{FIXED} does not exist and DAM4SAM_DIR is not set to the DAM4SAM source folder')
        src = alt
    return _copytree(src, dst, *args, **kwargs)


shutil.copytree = _copytree_with_source_folder

import mb_runner  # noqa: E402  (after the line above, so runner.dam_masks sees it)

if __name__ == '__main__':
    sys.exit(mb_runner.main())
