"""Direction B, multi-branch runner: the parts that are plain Python / numpy (no torch, no ground truth).

Branches (all on the same frozen SAM2.1-L image features of the frame; LOG.md 2026-11-19 14:44):
  D  DAM4SAM unchanged (the tracker's own step; leader and same-job reference)
  S  motion branch: SAMURAI's choice among the three mask candidates (Kalman filter), SAMURAI's memory rule and SAMURAI's reading
     of object pointers, ported from SAMURAI commit 76ba195 (sam2/sam2/modeling/sam2_base.py, sam2/sam2/utils/kalman_filter.py,
     configs/samurai/sam2.1_hiera_l.yaml); the prompted frame is DAM4SAM's (mask from the box)
  M  recent memory only: the six most recent non-empty frames, no long-term memory
  N  DAM4SAM with its long-term memory switched off: the previous frame and every 5th frame, empty frames skipped (must equal
     dam_gate_runner5's dam_nodrm run of the same sequence on the same GPU)
  R  read-only: DAM4SAM's read rule restricted to the frames on which D and S agreed when they were produced
  A  read-only: first-frame memory only, every ANCHOR_EVERY-th frame
  E  (trial jobs only) echo: D's own decode repeated with D's own memory; must equal D on every frame

Everything a branch may read is decided here; the tensors themselves stay inside the model's own functions (mb_runner.py).
"""
from __future__ import annotations

from collections import deque

import numpy as np

AGREE_IOU = 0.5                    # D and S "agree" on a frame: both non-empty and box IoU >= this (same value as the offline analysis)
ANCHOR_EVERY = 5
NUM_MASKMEM = 7
MAX_PTRS = 16
# SAMURAI configs/samurai/sam2.1_hiera_l.yaml
STABLE_FRAMES_THRESHOLD = 15
STABLE_IOUS_THRESHOLD = 0.3
MIN_OBJ_SCORE_LOGITS = -1.0
KF_SCORE_WEIGHT = 0.15
MEMORY_BANK_IOU_THRESHOLD = 0.5
MEMORY_BANK_OBJ_SCORE_THRESHOLD = 0.0
MEMORY_BANK_KF_SCORE_THRESHOLD = 0.0
NO_OBJ_SCORE = -1024.0


# ------------------------------------------------------------------ Kalman filter (port of SAMURAI's, numpy only)
class KalmanFilter:
    """Constant-velocity filter on (x, y, a, h) with the noise model of SAMURAI's kalman_filter.py (ByteTrack's).
    The update solves the linear system with numpy instead of scipy's Cholesky routines (same result up to rounding)."""

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)
        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement):
        measurement = np.asarray(measurement, float)
        mean = np.r_[measurement, np.zeros_like(measurement)]
        h = measurement[3]
        std = [2 * self._std_weight_position * h, 2 * self._std_weight_position * h, 1e-2, 2 * self._std_weight_position * h,
               10 * self._std_weight_velocity * h, 10 * self._std_weight_velocity * h, 1e-5, 10 * self._std_weight_velocity * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, covariance):
        std_pos = [self._std_weight_position * mean[3], self._std_weight_position * mean[3], 1e-2, self._std_weight_position * mean[3]]
        std_vel = [self._std_weight_velocity * mean[3], self._std_weight_velocity * mean[3], 1e-5, self._std_weight_velocity * mean[3]]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        mean = np.dot(mean, self._motion_mat.T)
        covariance = np.linalg.multi_dot((self._motion_mat, covariance, self._motion_mat.T)) + motion_cov
        return mean, covariance

    def project(self, mean, covariance):
        std = [self._std_weight_position * mean[3], self._std_weight_position * mean[3], 1e-1, self._std_weight_position * mean[3]]
        innovation_cov = np.diag(np.square(std))
        mean = np.dot(self._update_mat, mean)
        covariance = np.linalg.multi_dot((self._update_mat, covariance, self._update_mat.T))
        return mean, covariance + innovation_cov

    def update(self, mean, covariance, measurement):
        projected_mean, projected_cov = self.project(mean, covariance)
        b = np.dot(covariance, self._update_mat.T)                    # [8, 4]
        kalman_gain = np.linalg.solve(projected_cov, b.T).T           # projected_cov is symmetric: K = b @ inv(S)
        innovation = np.asarray(measurement, float) - projected_mean
        new_mean = mean + np.dot(innovation, kalman_gain.T)
        new_covariance = covariance - np.linalg.multi_dot((kalman_gain, projected_cov, kalman_gain.T))
        return new_mean, new_covariance

    @staticmethod
    def xyxy_to_xyah(bbox):
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if h == 0:
            h = 1
        return [(x1 + x2) / 2, (y1 + y2) / 2, w / h, h]

    @staticmethod
    def xyah_to_xyxy(bbox):
        xc, yc, a, h = bbox
        return [xc - a * h / 2, yc - h / 2, xc + a * h / 2, yc + h / 2]

    @staticmethod
    def _iou(b1, b2):
        if list(b2) == [0, 0, 0, 0]:
            return 0
        x1, y1, x2, y2 = b1
        x1_, y1_, x2_, y2_ = b2
        inter = max(0, min(x2, x2_) - max(x1, x1_)) * max(0, min(y2, y2_) - max(y1, y1_))
        union = (x2 - x1) * (y2 - y1) + (x2_ - x1_) * (y2_ - y1_) - inter
        return inter / union if union != 0 else 0

    def compute_iou(self, pred_xyah, bboxes):
        p = self.xyah_to_xyxy(pred_xyah)
        return [self._iou(p, b) for b in bboxes]


class MotionSelector:
    """SAMURAI's choice among the mask candidates of one frame (the samurai_mode part of _forward_sam_heads).
    select(ious, boxes) -> (index chosen, IoU of each candidate box with the box the filter predicts, or None while warming up)."""

    def __init__(self):
        self.kf = KalmanFilter()
        self.kf_mean = None
        self.kf_covariance = None
        self.stable_frames = 0
        self.frame_cnt = 0
        self.phase = None

    def select(self, ious, boxes_xyxy):
        ious = np.asarray(ious, float).reshape(-1)
        boxes = [[float(v) for v in b] for b in boxes_xyxy]
        kf_ious = None
        if (self.kf_mean is None and self.kf_covariance is None) or self.stable_frames == 0:
            self.phase = 'init'
            best = int(np.argmax(ious))
            self.kf_mean, self.kf_covariance = self.kf.initiate(self.kf.xyxy_to_xyah(boxes[best]))
            self.frame_cnt += 1
            self.stable_frames += 1
        elif self.stable_frames < STABLE_FRAMES_THRESHOLD:
            self.phase = 'warm'
            self.kf_mean, self.kf_covariance = self.kf.predict(self.kf_mean, self.kf_covariance)
            best = int(np.argmax(ious))
            if ious[best] > STABLE_IOUS_THRESHOLD:
                self.kf_mean, self.kf_covariance = self.kf.update(self.kf_mean, self.kf_covariance, self.kf.xyxy_to_xyah(boxes[best]))
                self.stable_frames += 1
            else:
                self.stable_frames = 0
            self.frame_cnt += 1
        else:
            self.phase = 'motion'
            self.kf_mean, self.kf_covariance = self.kf.predict(self.kf_mean, self.kf_covariance)
            kf_ious = np.asarray(self.kf.compute_iou(self.kf_mean[:4], boxes), float)
            weighted = KF_SCORE_WEIGHT * kf_ious + (1 - KF_SCORE_WEIGHT) * ious
            best = int(np.argmax(weighted))
            self.frame_cnt += 1
            if ious[best] < STABLE_IOUS_THRESHOLD:
                self.stable_frames = 0
            else:
                self.kf_mean, self.kf_covariance = self.kf.update(self.kf_mean, self.kf_covariance, self.kf.xyxy_to_xyah(boxes[best]))
        return best, kf_ious


def s_entry_valid(best_iou, obj_score, kf_score):
    """SAMURAI's test for a frame to be usable as memory"""
    return (best_iou > MEMORY_BANK_IOU_THRESHOLD and obj_score > MEMORY_BANK_OBJ_SCORE_THRESHOLD
            and (kf_score is None or kf_score > MEMORY_BANK_KF_SCORE_THRESHOLD))


# ------------------------------------------------------------------ what each branch may read
class SBank:
    """Memory of the motion branch, read the way SAMURAI reads its own.
    Mask memory: SAMURAI walks back from frame fi - 1 to frame 2, keeps frames that pass s_entry_valid until it has MAX_PTRS - 1
    of them, then appends frame fi - 1 if it is not among them; the newest six of that list are read, in that order.
    Object pointers: SAMURAI's pointer loop is the plain SAM 2 one -- the pointers of the TRUE frames fi - 1 .. fi - 15, valid or
    not, at their true distances. (Found by the independent review of 2026-11-19: an earlier version took the pointers from
    the selected frames.) Entries that can never be read again are dropped; the pointers of the last 15 frames are kept."""

    def __init__(self):
        self.entries = {}                                              # frame -> entry (tensors stay opaque here)
        self.valid = deque(maxlen=MAX_PTRS - 1)                        # frames >= 2 that passed the test, oldest first
        self.ptrs = {}                                                 # frame -> object pointer, the last MAX_PTRS - 1 decoded frames
        self.last = None

    def add(self, frame, entry, valid):
        self.entries[frame] = entry
        self.ptrs[frame] = entry['obj_ptr']
        for f in [f for f in self.ptrs if f <= frame - (MAX_PTRS - 1)]:
            del self.ptrs[f]
        if valid and frame >= 2:
            self.valid.append(frame)
        self.last = frame
        keep = set(self.valid) | {frame}
        for f in [f for f in self.entries if f not in keep]:
            del self.entries[f]

    def selection(self, fi):
        """frames SAMURAI would use as mask memory at frame fi, oldest first (the last one is the most recent for the model)"""
        sel = [f for f in self.valid if f <= fi - 1]
        if fi - 1 not in sel and (fi - 1) in self.entries:
            sel.append(fi - 1)
        return sel

    def view(self, fi):
        """non_cond_frame_outputs as DAM4SAM's read code (stride 1) must see it so that it reads what SAMURAI would read.
        Key fi - 1 - j holds the mask memory of the j-th newest selected frame and the object pointer of the true frame
        fi - 1 - j, marked non-empty (SAMURAI has no "skip empty frames" rule). DAM4SAM's mask loop reads keys fi - 1 .. fi - 6,
        its pointer loop reads every key's pointer at its true distance. Beyond the selection the keys carry a pointer only;
        that is possible only when at least six frames are selected (otherwise the mask loop would walk on into them), so with
        fewer than six selected frames -- the first frames of a sequence -- the pointers older than the selection are not read."""
        sel = self.selection(fi)
        n_sel = len(sel)
        out = {}
        for j in range(MAX_PTRS - 1):
            t = fi - 1 - j
            if t < 1:
                break
            if j < n_sel:
                e = dict(self.entries[sel[n_sel - 1 - j]])
                e['n_pixels_pos'] = 1
                if t in self.ptrs:
                    e['obj_ptr'] = self.ptrs[t]
            elif n_sel >= NUM_MASKMEM - 1 and t in self.ptrs:
                e = {'obj_ptr': self.ptrs[t], 'n_pixels_pos': 1, 'maskmem_features': None, 'maskmem_pos_enc': None, 'pointer_only': True}
            else:
                continue
            out[t] = e
        return out


class MBank:
    """Own memory of a branch that reads with DAM4SAM's rule on the true frame indices and never promotes a frame to the long-term
    memory. stride 1 (branch M): the six most recent non-empty frames. stride 5 (branch N): the previous frame and the non-empty
    frames on DAM4SAM's every-5th-frame grid -- DAM4SAM with its long-term memory switched off (dam_gate_runner5's dam_nodrm).
    Pointers: the non-empty ones among the previous MAX_PTRS - 1 frames. Frames that can never be read again are dropped."""

    KEEP_NONEMPTY = NUM_MASKMEM + 1

    def __init__(self, stride=1):
        self.entries = {}
        self.stride = int(stride)

    def add(self, frame, entry):
        self.entries[frame] = entry
        recent = {f for f in self.entries if f > frame - MAX_PTRS}
        nonempty = sorted((f for f, e in self.entries.items() if int(e['n_pixels_pos']) >= 1), reverse=True)
        keep = recent | set(nonempty[:self.KEEP_NONEMPTY])
        if self.stride > 1:                                           # the newest non-empty frames on the stride grid
            keep |= set([f for f in nonempty if f % self.stride == 0][:self.KEEP_NONEMPTY])
        for f in [f for f in self.entries if f not in keep]:
            del self.entries[f]

    def view(self, fi):
        return self.entries


class RView:
    """What the consensus read-out may read: D's own stored outputs of the frames on which D and S agreed. Updated once per
    frame; never holds anything D does not hold."""

    def __init__(self):
        self.agree = {}                                                # frame -> bool
        self.non_cond = {}

    def note(self, frame, agree):
        self.agree[frame] = bool(agree)

    def view(self, fi, d_cond, d_non_cond):
        f = fi - 1
        if self.agree.get(f) and f in d_non_cond:
            self.non_cond[f] = d_non_cond[f]
        for k in [k for k in self.non_cond if k not in d_non_cond]:   # a frame DAM4SAM moved to its long-term memory
            del self.non_cond[k]
        cond = {t: e for t, e in d_cond.items() if t == 0 or self.agree.get(t)}
        return cond, self.non_cond


def dam_read_rule(fi, cond_frames, non_cond, stride, num_maskmem=NUM_MASKMEM, max_cond=4):
    """Frames DAM4SAM's _prepare_memory_conditioned_features reads for the mask memory at frame fi (a pure-Python copy of its
    index logic, used by the tests and the log; the model itself runs its own code).
    cond_frames: iterable of conditioning frame indices; non_cond: {frame: n_pixels_pos}. Returns (cond selected, recent frames)."""
    cond_frames = sorted(cond_frames)
    assert 0 in cond_frames, 'DAM4SAM reads cond_frame_outputs[0] unconditionally'
    selected = set()                                                   # DAM4SAM's select_closest_cond_frames (sam2_utils.py)
    before = max((t for t in cond_frames if t < fi - 1), default=None)
    if before is not None and before >= 0:
        selected.add(before)
    selected.add(0)
    if max_cond != -1:
        remain = max(max_cond - len(selected), 0)
        selected |= set(sorted((t for t in cond_frames if t not in selected and t != fi - 1), key=lambda t: abs(t - fi))[:remain])
    else:
        selected |= {t for t in cond_frames if t != fi - 1}
    selected = sorted(selected)
    ram = []
    prev = None
    for i in range(num_maskmem - 1 - (len(selected) - 1)):
        if i == 0:
            prev = fi - 1
            ok = (prev in non_cond or prev in cond_frames) and (non_cond.get(prev, 1 if prev in cond_frames else 0) >= 1) and prev not in selected
            if not ok:
                while True:
                    prev -= 1
                    if prev > 0:
                        if prev in non_cond and non_cond[prev] >= 1 and prev not in selected:
                            ok = True
                            break
                    else:
                        break
        elif prev >= 0:
            prev = ((prev - 1) // stride) * stride
            ok = prev in non_cond and non_cond[prev] >= 1 and prev not in selected
            if not ok:
                while True:
                    prev -= stride
                    if prev > 0:
                        if prev in non_cond and non_cond[prev] >= 1 and prev not in selected:
                            ok = True
                            break
                    else:
                        break
        else:
            ok = False
        if ok:
            ram.append(prev)
    return selected, sorted(ram)


# ------------------------------------------------------------------ geometry and per-frame records
def rect_of(mask):
    """tight rectangle (x, y, w, h; w = max - min + 1) of a 2-d boolean array, (0, 0, 0, 0) if it is empty"""
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return 0, 0, 0, 0
    cols = np.flatnonzero(mask.any(0))
    return int(cols[0]), int(rows[0]), int(cols[-1] - cols[0] + 1), int(rows[-1] - rows[0] + 1)


def xyxy_of(mask):
    """SAMURAI's candidate box: [x_min, y_min, x_max, y_max] of the foreground, [0, 0, 0, 0] if empty"""
    x, y, w, h = rect_of(mask)
    return [0, 0, 0, 0] if w == 0 else [x, y, x + w - 1, y + h - 1]


def encode_mask_fast(mask):
    """the string mask_io.encode_mask gives (VOT text mask), without scanning the whole frame for foreground coordinates"""
    mask = np.asarray(mask)
    x, y, w, h = rect_of(mask)
    if w == 0:
        return 'm0,0,0,0,0', (0, 0, 0, 0)
    flat = np.ascontiguousarray(mask[y:y + h, x:x + w]).astype(np.uint8).ravel(order='C')
    boundaries = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    lengths = np.diff(np.concatenate(([0], boundaries, [flat.size]))).tolist()
    if flat[0]:
        lengths.insert(0, 0)
    return 'm' + ','.join(str(v) for v in [x, y, w, h, *lengths]), (x, y, w, h)


def box_iou(a, b):
    if a[2] <= 0 or a[3] <= 0 or b[2] <= 0 or b[3] <= 0:
        return 0.0
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter > 0 else 0.0


def mask_iou(a, b):
    """IoU of two boolean arrays; -1 when both are empty"""
    u = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / u) if u else -1.0


PAIR_NAMES = ['mask_iou', 'alt_iou', 'alt_score', 'in_logit']
SCAL_NAMES = ['ran', 'obj', 'iou0', 'iou1', 'iou2', 'chosen', 'n_low', 'bx', 'by', 'bw', 'bh',
              'c0x', 'c0y', 'c0w', 'c0h', 'c1x', 'c1y', 'c1w', 'c1h', 'c2x', 'c2y', 'c2w', 'c2h',
              's_phase', 's_stable', 's_kf0', 's_kf1', 's_kf2', 's_best_iou', 's_kf_score', 's_valid', 'mem_n', 'mem_newest',
              'logit_mean', 'logit_p10', 'unsure']


def pair_features(cands):
    """the values of pair_features_ref (below), with all mask overlaps taken as matrix products"""
    names = list(cands)
    if not names:
        return {}
    K = len(names)
    chosen_idx = [cands[n][1] for n in names]
    logit = np.stack([np.asarray(cands[n][0][cands[n][1]], np.float32).ravel() for n in names])
    ch = (logit > 0).astype(np.float32)
    area = ch.sum(1)
    inter = ch @ ch.T
    union = area[:, None] + area[None, :] - inter
    alt_iou = np.full((K, K), -1.0); alt_idx = np.full((K, K), -1.0)
    for a, n in enumerate(names):
        ks = [k for k in range(len(cands[n][0])) if k != chosen_idx[a]]
        if not ks:
            continue
        am = (np.stack([np.asarray(cands[n][0][k], np.float32).ravel() for k in ks]) > 0).astype(np.float32)
        ai = am @ ch.T
        au = am.sum(1)[:, None] + area[None, :] - ai
        iou = np.where(au > 0, ai / np.where(au > 0, au, 1), -1.0)
        for b in range(K):
            alt_iou[a, b], alt_idx[a, b] = max((float(iou[j, b]), float(ks[j])) for j in range(len(ks)))
    inl = logit @ ch.T                                                 # sum of a's chosen logits inside b's chosen mask
    out = {}
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            if a == b:
                continue
            v = [float(inter[a, b] / union[a, b]) if union[a, b] > 0 else -1.0, -1.0, -1.0, -99.0]
            if area[b] > 0:
                v[1], v[2] = float(alt_iou[a, b]), float(alt_idx[a, b])
                v[3] = float(np.clip(inl[a, b] / area[b], -32.0, 32.0))
            out[(na, nb)] = v
    return out


def pair_features_ref(cands):
    """cands: {branch: (logits [k, s, s] float, chosen index)} for the branches that ran on this frame.
    For every ordered pair (a, b):
      mask_iou   IoU of the two chosen low-resolution masks (-1 if both empty)
      alt_iou    largest IoU between a candidate of a that was NOT chosen and b's chosen mask (-1 if b is empty or a has no other candidate)
      alt_score  index of that candidate (its predicted IoU is in the scalar table)
      in_logit   mean of a's chosen logit map inside b's chosen mask, clipped to [-32, 32] (-99 if b is empty)"""
    names = list(cands)
    chosen = {n: (cands[n][0][cands[n][1]] > 0) for n in names}
    alts = {n: [(k, cands[n][0][k] > 0) for k in range(len(cands[n][0])) if k != cands[n][1]] for n in names}
    out = {}
    for a in names:
        la = cands[a][0][cands[a][1]]
        for b in names:
            if a == b:
                continue
            mb = chosen[b]
            nb = int(mb.sum())
            v = [mask_iou(chosen[a], mb), -1.0, -1.0, -99.0]
            if nb:
                best = (-1.0, -1.0)
                for k, m in alts[a]:
                    best = max(best, (mask_iou(m, mb), float(k)))
                v[1], v[2] = best
                v[3] = float(np.clip(la[mb].mean(), -32.0, 32.0))
            out[(a, b)] = v
    return out


def cand_rects(logits):
    """tight rectangles (x, y, w, h) of the candidates of one branch at the resolution of the logit maps"""
    return [rect_of(l > 0) for l in logits]


def logit_stats(chosen_map):
    """(mean and 10th percentile of the logits inside the chosen mask, share of pixels with |logit| < 1 relative to the mask
    area); NaNs for an empty mask. The same three numbers as hygiene_runner4.features, on the low-resolution map."""
    pos = chosen_map > 0
    n = int(pos.sum())
    if not n:
        return float('nan'), float('nan'), float('nan')
    inside = chosen_map[pos]
    return float(inside.mean()), float(np.percentile(inside, 10)), float((np.abs(chosen_map) < 1.0).sum() / n)
