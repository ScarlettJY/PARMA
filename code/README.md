# PARMA source code (CS 566 final project)

Code for the six memory branches, the cue computation, the arbiter training and the online runner.
The source files are unchanged copies of the code used for the paper (arXiv:2611.38094); their hashes are in `SHA256SUMS`.

## Layout

| Folder | Contents |
|---|---|
| `1-branches/` | Runs DAM4SAM and, on the same image features, the S, M, N, R and A branches (`mb_runner.py`). Memory rules are in `mb_core.py`. |
| `2-arbiter/` | Clustering (`b_common.py`), the 95 cues (`arbiter_feats.py`, `b_probe_lib.py`), training and cross-validation (`train_arbiter.py`), causal offline evaluation (`dled_offline*.py`), scoring (`score_mb.py`). |
| `3-online/` | The online runner (`sl_online.py`, `sl_selector.py` and the worker processes). |

## What is needed to run it

Not included: SAM 2.1 code and weights, DAM4SAM (the version is recorded in `1-branches/dam-source-reference.json`),
SENTRY-D4S (used by the online variant), the benchmark datasets and the trained arbiter file.
The scripts expect the folder layout of our experiment machines, so paths have to be adapted. This is research code, not a one-command demo.

Python with PyTorch, NumPy, pandas and scikit-learn.

## Third-party code

`mb_runner.py` wraps DAM4SAM's `track_step`. The S branch in `mb_core.py` is a port of SAMURAI's Kalman filter,
candidate selection and memory rule. See those repositories for their licences.

## About the comments

Some comments refer to our internal experiment log and folder names, a few of them in Chinese. They can be ignored.
