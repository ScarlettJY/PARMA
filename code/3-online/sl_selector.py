"""The selector of the SENTRY-led tracker, frame by frame (整体中部分 window, 2026-11-21).

At frame t it holds the branch records of frames 0..t of the DAM4SAM multi-branch run (D, S, M, N, R, A) and SENTRY-D4S's
mask rectangles of frames 0..t, and nothing later. It decides whether frame t's output is SENTRY's box or the box of one of
D, S, M, N, R, with direction B's own code, called on the records so far:

    arbiter_feats.features   the feature rows (the same function the training and the offline evaluation use)
    version['model'].predict the fixed version (results/arb-look1-version.pkl), unchanged
    arbiter_feats.policy     "frame" output rule with the version's margin
    sentry_lead_r7.transfer  the three conditions of reading 7

The only code of its own is bookkeeping: it lays the per-frame records out in the arrays score_mb.build would read from a
finished run (same dtypes), and keeps every source's last valid box (the box the offline evaluation writes when the picked
source outputs nothing on a frame). No ground truth: the arrays direction B fills from GT (frame values, the "present" flags)
are given as constants; the feature rows, the prediction and the two rules do not read them.

On a frame where D, S, M, N, R form one cluster nothing is computed: the offline code has no row for such a frame and its
choice is the leader.
"""
from __future__ import annotations

import hashlib, pickle, sys, time
from pathlib import Path

import numpy as np

VECTORS = ('ptr', 'raw', 'mem')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class OnlineSelector:
    def __init__(self, dirb, version_path, key, image_size, first_box, codes, scal_names, pair_names, version_sha=None, vec_dtype=np.float16):
        dirb = Path(dirb)
        for p in (dirb / 'mb', dirb):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import arbiter_feats as AF
        import b_common as C
        import sentry_lead_r7 as R7
        from b_cache import mask_stats
        self.AF, self.C, self.R7, self.mask_stats = AF, C, R7, mask_stats
        if version_sha is not None:
            assert sha(version_path) == version_sha, 'not the fixed version'
        self.version = pickle.load(open(version_path, 'rb'))
        self.kind, self.policy = self.version['kind'], tuple(self.version['policy'])
        assert self.kind.startswith('level ') and self.policy[0] == 'frame', (self.kind, self.policy)
        self.names = list(self.version['names'])
        self.key, self.size = key, np.array(image_size, float)
        self.codes, self.scal_names, self.pair_names = list(codes), list(scal_names), list(pair_names)
        self.col = {c: j for j, c in enumerate(self.scal_names)}
        self.group = list(AF.GROUP)
        self.k_of = [self.codes.index(c) for c in self.group]
        self.first = np.array([float(v) for v in first_box])
        self.vec_dtype = vec_dtype
        self.n = 0
        self.cap = 0
        self.vec = {}                                                  # name -> [K, cap, dim]; allocated when the size is known
        self.ptr0 = np.zeros(0, np.float16)
        self._grow(1024)
        self.seconds = []

    # ------------------------------------------------------------------ storage
    def _grow(self, cap):
        K, G, NS, NP = len(self.codes), len(self.group), len(self.scal_names), len(self.pair_names)
        new = {'scal': np.full((K, cap, NS), np.nan, np.float32), 'pair': np.full((cap, K, K, NP), np.nan, np.float32),
               'agree': np.zeros(cap, bool), 'drm': np.zeros(cap, np.int32),
               'B': np.zeros((G, cap, 4)), 'area': np.zeros((G, cap)), 'ncomp': np.zeros((G, cap)), 'big': np.zeros((G, cap)),
               'tight': np.zeros((G, cap, 4)), 'F': np.zeros((G, cap, 4)), 'Bs': np.zeros((cap, 4)), 'Fs': np.zeros((cap, 4))}
        new['scal'][:, :, self.col['ran']] = 0.0
        for k, v in new.items():
            if self.cap:
                old = getattr(self, k)
                v[(slice(None), slice(0, self.cap)) if k not in ('pair', 'agree', 'drm', 'Bs', 'Fs') else slice(0, self.cap)] = old
            setattr(self, k, v)
        for name, old in list(self.vec.items()):
            v = np.full((K, cap, old.shape[2]), np.nan, self.vec_dtype)
            v[:, :self.cap] = old
            self.vec[name] = v
        self.cap = cap

    @staticmethod
    def _valid(b):
        return bool(np.isfinite(b).all() and b[2] > 0 and b[3] > 0)

    def _stats(self, text):
        area, ncomp, big, _, tight = self.mask_stats(text)
        return area, ncomp, big, tight

    # ------------------------------------------------------------------ frame 0
    def start(self, d_mask_text=None, mstat0=None):
        """frame 0: every source is the prompt box; the mask of the prompted frame gives the mask statistics of frame 0"""
        assert self.n == 0
        if mstat0 is None and d_mask_text is not None and d_mask_text.startswith('m') and d_mask_text != 'm0,0,0,0,0':
            mstat0 = self._stats(d_mask_text)
        for j in range(len(self.group)):
            self.B[j, 0] = self.first
            if mstat0 is not None:
                self.area[j, 0], self.ncomp[j, 0], self.big[j, 0], self.tight[j, 0] = mstat0
            else:
                self.area[j, 0] = self.first[2] * self.first[3]; self.ncomp[j, 0] = 1; self.big[j, 0] = self.area[j, 0]; self.tight[j, 0] = self.first
            self.F[j, 0] = self.first
        self.Bs[0] = self.first; self.Fs[0] = self.first
        self.n = 1
        return {'frame': 0, 'src': 'SENTRY', 'box': self.first.tolist(), 'multi': False, 'member': 0, 'transfer': -1}

    # ------------------------------------------------------------------ frames >= 1
    def step(self, t, scal, pair, agree, drm, vectors, sentry_rect, masks=None, mstat=None, ptr0=None):
        """scal [K, NS], pair [K, K, NP], vectors {name: [K, dim]}: frame t's rows exactly as mb_runner stores them.
        masks {code: VOT text mask or '-'} of D, S, M, N, R (or mstat {code: (area, pieces, largest piece, rectangle)}).
        sentry_rect: the rectangle of SENTRY's mask on frame t, (0, 0, 0, 0) if it is empty. Returns the decision of frame t."""
        t0 = time.perf_counter()
        assert t == self.n and t >= 1, (t, self.n)
        if t >= self.cap:
            self._grow(self.cap * 2)
        AF, C, R7 = self.AF, self.C, self.R7
        self.scal[:, t] = scal; self.pair[t] = pair; self.agree[t] = bool(agree); self.drm[t] = int(drm)
        for name, v in (vectors or {}).items():
            v = np.asarray(v)
            if name not in self.vec:
                self.vec[name] = np.full((len(self.codes), self.cap, v.shape[-1]), np.nan, self.vec_dtype)
            self.vec[name][:, t] = v
        if ptr0 is not None and np.asarray(ptr0).size:
            self.ptr0 = np.asarray(ptr0)
        for j, c in enumerate(self.group):
            k = self.k_of[j]
            ran = self.scal[k, t, self.col['ran']] == 1
            if ran:                                                    # as score_mb.build reads a finished run
                self.B[j, t] = self.scal[k, t, self.col['bx']:self.col['bx'] + 4]
                self.area[j, t], self.ncomp[j, t], self.big[j, t], self.tight[j, t] = mstat[c] if mstat is not None else self._stats(masks[c])
            self.F[j, t] = self.B[j, t] if self._valid(self.B[j, t]) else self.F[j, t - 1]
        self.Bs[t] = sentry_rect
        self.Fs[t] = self.Bs[t] if self._valid(self.Bs[t]) else self.Fs[t - 1]
        self.n = n = t + 1

        B = self.B[:, :n]; E = C.empty_flags(B)
        one = slice(t, t + 1)
        lab_t = C.clusters(C.agreement(B[:, one], E[:, one]), C.TAU)[:, 0]
        out = {'frame': t, 'multi': bool((lab_t != lab_t[0]).any()), 'member': 0, 'transfer': -1, 'clusters': lab_t.tolist()}
        if out['multi']:
            G = len(self.group)
            d = {'key': self.key, 'n': n, 'B': B, 'E': E, 'V': np.zeros((G, n)), 'O': np.zeros((G, n)), 'den': 1.0, 'size': self.size,
                 'present': np.arange(n) > 0, 'area_px': self.area[:, :n], 'ncomp': self.ncomp[:, :n], 'big': self.big[:, :n], 'tight': self.tight[:, :n]}
            rec = {'codes': np.array(self.codes), 'scal_names': np.array(self.scal_names), 'scal': self.scal[:, :n], 'pair': self.pair[:n],
                   'agree': self.agree[:n], 'drm': self.drm[:n], 'ptr0': self.ptr0}
            for name in VECTORS:                                       # a finished run holds all three; before the first one arrives: missing values
                rec[name] = self.vec[name][:, :n] if name in self.vec else np.full((len(self.codes), n, 1), np.nan, np.float32)
            X, N, R, T, _, P = AF.features(d, rec, need_present=False)
            assert list(N[4]) == self.names, 'the feature columns are not the version\'s'
            assert np.array_equal(P['lab'][:, t], lab_t) and P['multi'][t]
            rows = np.flatnonzero(T == t)
            level = int(self.kind[-1])
            x = X[4].astype(np.float32)[rows][:, :len(N[level])].astype(np.float64)   # train_arbiter.one stores float32; design() takes the level's columns
            pred_t = self.version['model'].predict(x)
            pred = np.zeros(len(T)); pred[rows] = pred_t               # earlier frames' rows do not enter frame t's choice ("frame" rule)
            choice = AF.policy(P, pred, R, T, self.policy[2])
            tr = R7.transfer(choice, P['lab'], B, E, self.Bs[:n], C.empty_flags(self.Bs[:n]))
            out.update(member=int(choice[t]), transfer=int(tr[t]), reps=R[rows].tolist(), predicted=[float(v) for v in pred_t])
        j = out['transfer']
        out['src'] = self.group[j] if j >= 0 else 'SENTRY'
        out['box'] = (self.F[j, t] if j >= 0 else self.Fs[t]).tolist()
        out['raw_empty'] = (not self._valid(self.B[j, t])) if j >= 0 else (not self._valid(self.Bs[t]))
        self.seconds.append(time.perf_counter() - t0)
        return out
