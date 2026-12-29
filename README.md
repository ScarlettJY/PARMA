# PARMA: PARallel Memory Arbitration Policies for SAM-Based Visual Object Tracking

[Paper (arXiv:2611.38094)](https://arxiv.org/abs/2611.38094) · [Project website](https://parma-cs566.vercel.app/) · [Slides](website/assets/slides.pdf) · [Presentation video](website/assets/presentation.mp4)

![PARMA compared with other trackers on videos with look-alike distractors](website/assets/fig-teaser.png)

PARMA runs several memory policies in parallel on one frozen SAM 2.1 model. Each branch keeps its own tracking history, and a small learned arbiter decides, frame by frame, which branch's box to output. No branch's memory is changed by that decision, and SAM itself is not fine-tuned.

![Method overview](website/assets/method.png)

## Results

Success AUC (x100). All six SAM 2.1-L trackers were scored with the same box read-out and the official protocol.

| Tracker | LaSOT | LaSOT-ext | UAV123 | NFS |
|---|---|---|---|---|
| **PARMA** | **77.20** | **63.30** | **71.56** | **70.42** |
| SENTRY-D4S | 75.58 | 60.65 | 71.28 | 70.27 |
| DAM4SAM | 74.78 | 61.38 | 71.19 | 70.26 |
| SAMURAI | 74.88 | 59.96 | 71.33 | 70.23 |
| HiM2SAM | 74.46 | 60.42 | 70.58 | 67.14 |
| SAM 2.1 | 69.49 | 57.24 | 68.84 | 69.46 |

LaSOT results are descriptive, because the final variant was chosen after seeing them. The LaSOT-ext test was registered in advance. Absolute NFS scores are not comparable with other papers. See the website and the paper for precision scores, TNL2K, ablations and limitations.

## Repository layout

| Folder | Contents |
|---|---|
| [`code/1-branches`](code/1-branches) | The memory branches, run on shared image features |
| [`code/2-arbiter`](code/2-arbiter) | Clustering, the 95 cues, arbiter training and offline evaluation |
| [`code/3-online`](code/3-online) | The online runner |
| [`website`](website) | Static source of the project website, with the slides, talk, proposal and mid-term report |

This is research code, not a one-command demo. SAM 2.1, DAM4SAM, SENTRY-D4S, the benchmark datasets, the trained arbiter file and the raw experiment records are not included. See [`code/README.md`](code/README.md) for what is needed to run it.

To view the website locally: `python3 -m http.server -d website`

## Authors

- Paper: Yitong Wang, Haoyang Tang, Jiayi Jiang, Mohit Gupta and Hongyi Wang
- CS 566 project team (University of Wisconsin-Madison): Yitong Wang, Jiayi Jiang, Lantian Yang and Wenxuan Li

## Third-party material

The code wraps DAM4SAM, and the S branch is a port of SAMURAI's motion filter, candidate selection and memory rule. See those projects for their licences. Video frames come from LaSOT and are subject to its licence.
