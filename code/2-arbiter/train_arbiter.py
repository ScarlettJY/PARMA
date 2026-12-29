#!/usr/bin/env python3
"""Direction B: train and cross-validate the first arbiter on the branch records of the LaSOT TRAINING sequences, and -- only
if the gate written in LOG.md (2026-11-19, entries 15:12 and 15:57) is passed and --eval-v is given -- evaluate that one
version on V.

usage: python3 -B train_arbiter.py <batch.tar ...> --meta-dir DIR [--out results/arb1] [--workers 8] [--eval-v]

Fixed before any record existed:
  candidates    D, S, M, N, R (leader D); a choice is made only on frames with more than one cluster
  models        level 1-4: gradient boosting on the four nested feature levels of arbiter_feats.py (parameters of the step-1
                probe); "small": ridge regression on twelve named columns (arbiter_feats.SMALL), a low-capacity control
  outputs       "frame": per frame the best-predicted cluster, D unless another is better by more than a margin (0, .05, .1, .2);
                "latch": collect inside an episode, switch once (wait 10 or 30 frames, margin .05, .1, .2), stay until it ends
  validation    10 folds by class on the training sequences
  which version the small model at its best output unless level 4 at its best output beats it by more than one paired s.e.
  gate          that version must reach >= 25% of the cluster-level bound of the held-out training sequences with a paired
                gain > 2 standard errors; only then is it evaluated on V, once (levels and the other model are printed as controls).

Added 2026-11-19 (LOG.md entry "the second baseline"), after the V pass showed that branch R as the output is itself better
than D, and before any training record was read:
  second baseline  "R as the output" (no training). Printed next to every result: R - D, and the version minus R (paired).
  reading 6        on V, the version minus R as the estimate for the 267 sequences: > 0 and > 2 s.e. -> the arbiter is the
                   candidate for a full LaSOT run; otherwise the candidate is R itself.
Amended the same evening (LOG.md entry "written before training"), still before any training record was read:
  gate, part (ii)  the version must also beat "R as the output" on the held-out training sequences: paired difference > 0 and
                   > 2 s.e. Both parts must pass before V is evaluated.
  standard errors  decisions use the s.e. WITHOUT the finite-population correction; the corrected one is printed in brackets.
  reading 5        must hold against D of the same job AND against the mean of all DAM4SAM runs of each V sequence
                   (results/v-dam4sam-runs.json, written by dam_runs_v.py).
Frozen 2026-11-19 evening for the next round (full-length training sequences from the external GPUs; LOG.md "frozen"):
  reading 5        the line is the coordinating session's: >= +0.8 points over D of the same job on V and > 2 s.e. without
                   the correction; the estimate against the mean of all DAM4SAM runs is printed, not required.
  --gate-se        2.5 at the first of the two pre-agreed looks, 2 at the second. --outside: also report the version on the
                   held-out sequences that are not in a given list (the 140 whose first frames were used on 2026-11-19).
  training set     every LaSOT training sequence given (a metadata file without a pick label counts as pick 'T').
"""
import argparse, json, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

import arbiter_feats as AF
import b_common as C
import b_probe_lib as L
import score_mb as S

GBR = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
POLICIES = [('frame', 0, d) for d in (0.0, 0.05, 0.1, 0.2)] + [('latch', w, d) for w in (10, 30) for d in (0.05, 0.1, 0.2)]
MODELS = ['level 1', 'level 2', 'level 3', 'level 4', 'small']
FOLDS = 10
GATE_SHARE, GATE_SE = 0.25, 2.0
READ5 = 0.8                    # points over D of the same job on V needed for a full LaSOT run (archived SENTRY-D4S minus DAM4SAM)


def pname(p):
    return f'frame, margin {p[2]}' if p[0] == 'frame' else f'latch, wait {p[1]}, margin {p[2]}'


def one(args):
    key, path, member, meta_dir = args
    files = S.read_run(path, member)
    if key.startswith('LaSOT_train__'):
        meta = json.loads((Path(meta_dir) / f'{key}.meta.json').read_text())
        size = json.loads((Path(meta_dir) / f'{key}.json').read_text())['image_size']
        pick = (meta.get('selection') or {}).get('label') or 'T'       # 'T': a training sequence without a pick label (full-length runs)
    else:
        seq = C.SNAP / 'sequences' / key
        meta = json.loads((seq / 'metadata.json').read_text())
        size = json.loads((seq / 'sequence.json').read_text())['image_size']
        pick = 'V'
    d = S.build(key, files, meta, size)
    X, N, R, T, Y, P = AF.features(d, AF.load_records(files), need_present=False)
    b = L.bounds(P)
    slim = {k: P[k] for k in ('lab', 'multi', 'V', 'den', 'n', 'm')}
    return {'key': key, 'pick': pick, 'cls': key.split('__')[1].rsplit('-', 1)[0], 'X': X[4].astype(np.float32), 'names': N, 'R': R, 'T': T, 'Y': Y,
            'present': P['present'][T], 'P': slim, 'leader': b['leader'], 'cluster': b['cluster'],
            'r_value': float(P['V'][AF.GROUP.index('R')].sum() / P['den'])}


class Small:
    """ridge regression on the twelve columns; standardised on the training rows, missing values at the mean"""

    def fit(self, X, Y):
        self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0)
        self.mu = np.where(np.isfinite(self.mu), self.mu, 0.0); self.sd = np.where(np.isfinite(self.sd) & (self.sd > 0), self.sd, 1.0)
        self.model = Ridge(alpha=1.0).fit(self._z(X), Y)
        return self

    def _z(self, X):
        return np.nan_to_num((X - self.mu) / self.sd, nan=0.0, posinf=0.0, neginf=0.0)

    def predict(self, X):
        return self.model.predict(self._z(X))


def design(s, name, names):
    if name == 'small':
        return AF.small_matrix(s['X'], names[4])
    return s['X'][:, :len(names[int(name[-1])])]


def fit(seqs, name, names):
    rows = [(s['present']) & (s['T'] % 2 == 0) for s in seqs]
    X = np.concatenate([design(s, name, names)[r] for s, r in zip(seqs, rows)]).astype(np.float64)
    Y = np.concatenate([s['Y'][r] for s, r in zip(seqs, rows)])
    if name == 'small':
        return Small().fit(X, Y), len(X)
    X[:, ~np.isfinite(X).any(0)] = 0.0                                 # a column with no value at all cannot be binned; as a constant it is never used
    return HistGradientBoostingRegressor(**GBR).fit(X, Y), len(X)


def apply(model, s, name, names):
    """{policy: value of the arbiter's output on this sequence}"""
    if not len(s['R']):
        return {p: s['leader'] for p in POLICIES}
    pred = model.predict(design(s, name, names).astype(np.float64))
    out = {}
    for p in POLICIES:
        ch = AF.policy(s['P'], pred, s['R'], s['T'], p[2]) if p[0] == 'frame' else AF.policy_latch(s['P'], pred, s['R'], s['T'], p[1], p[2])
        out[p] = L.value(s['P'], ch)
    return out


def stat(vals, seqs):
    v = np.array(vals); lead = np.array([s['leader'] for s in seqs]); clus = np.array([s['cluster'] for s in seqs])
    g = v - lead
    se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else float('nan')
    share = g.mean() / (clus - lead).mean() if (clus - lead).mean() > 0 else float('nan')
    return g.mean(), se, share, int((g > 0.02).sum()), int((g < -0.02).sum())


def line(name, vals, seqs):
    g, se, share, up, down = stat(vals, seqs)
    print(f'   {name:46s} {g * 100:+6.2f} ({se * 100:4.2f})  {share:6.1%} of the bound   better / worse by > 0.02: {up} / {down}')
    return g, se, share


def against_r(name, vals, seqs):
    """paired difference to "R as the output" on the same sequences"""
    d = np.array(vals) - np.array([s['r_value'] for s in seqs])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
    print(f'   {name:46s} {d.mean() * 100:+6.2f} ({se * 100:4.2f})  minus R, paired   better / worse than R by > 0.02: {int((d > 0.02).sum())} / {int((d < -0.02).sum())}')
    return float(d.mean()), float(se)


def cross_validate(train, names):
    classes = sorted({s['cls'] for s in train})
    fold_of = {c: i % FOLDS for i, c in enumerate(classes)}
    out = {m: {p: {} for p in POLICIES} for m in MODELS}
    for f in range(FOLDS):
        tr = [s for s in train if fold_of[s['cls']] != f]; te = [s for s in train if fold_of[s['cls']] == f]
        if not te or not tr:
            continue
        for m in MODELS:
            model, _ = fit(tr, m, names)
            for s in te:
                for p, v in apply(model, s, m, names).items():
                    out[m][p][s['key']] = v
    return out


def choose(cv, train):
    """(model, policy) by the rule fixed in advance, and the numbers behind it"""
    best = {}
    for m in ('level 4', 'small'):
        best[m] = max(POLICIES, key=lambda p: (round(stat([cv[m][p][s['key']] for s in train], train)[0], 6), p[0] == 'latch', p[1], p[2]))
    a = np.array([cv['level 4'][best['level 4']][s['key']] for s in train]); b = np.array([cv['small'][best['small']][s['key']] for s in train])
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
    use = 'level 4' if (se > 0 and d.mean() > se) else 'small'
    return use, best[use], best, float(d.mean()), float(se)


def v_readings(V, chosen_vals, label):
    """readings 5 and 6 on the 45 sequences of V; returns (reading 5 passed, reading 6 passed)"""
    # estimates for the 267 sequences V was drawn from; (s.e. without the finite-population correction; with it); decisions use the first
    est, ese, ese2 = C.design_mean_both({s['key']: v - s['leader'] for s, v in zip(V, chosen_vals)})
    bnd, bse, bse2 = C.design_mean_both({s['key']: s['cluster'] - s['leader'] for s in V})
    ok5 = est * 100 >= READ5 and est > 2 * ese                         # the line for a full LaSOT run, set by the coordinating session
    print(f'\n   READING 5, against D of the same job: {label}: {est * 100:+.2f} points ({ese * 100:.2f}; {ese2 * 100:.2f}); bound {bnd * 100:+.2f} ({bse * 100:.2f}; {bse2 * 100:.2f})')
    runs = Path(__file__).resolve().parent / 'results' / 'v-dam4sam-runs.json'
    if runs.is_file():
        mean_d = {k: v['mean'] for k, v in json.loads(runs.read_text()).items()}
        em, emse, emse2 = C.design_mean_both({s['key']: v - mean_d[s['key']] for s, v in zip(V, chosen_vals)})
        print(f'   READING 5, against the mean of all DAM4SAM runs of each sequence: {em * 100:+.2f} points ({emse * 100:.2f}; {emse2 * 100:.2f})')
    else:
        print('   READING 5 against the mean of all DAM4SAM runs: results/v-dam4sam-runs.json is missing (run dam_runs_v.py)')
    print(f'   READING 5 -> {"PASSED" if ok5 else "NOT ENOUGH for a full LaSOT run"} (needs >= +{READ5} against D of the same job and > 2 s.e. without the correction; the second baseline is reported, not required)')
    r6, r6se, r6se2 = C.design_mean_both({s['key']: v - s['r_value'] for s, v in zip(V, chosen_vals)})
    rr, rrse, rrse2 = C.design_mean_both({s['key']: s['r_value'] - s['leader'] for s in V})
    ok6 = r6 > 0 and r6 > 2 * r6se
    print(f'   READING 6: the same version minus R as the output: {r6 * 100:+.2f} points ({r6se * 100:.2f}; {r6se2 * 100:.2f}); R itself is {rr * 100:+.2f} ({rrse * 100:.2f}; {rrse2 * 100:.2f}) over D'
          f' -> {"THE ARBITER is the candidate for a full LaSOT run" if ok6 else "NOT SHOWN TO ADD OVER R: the candidate for a full LaSOT run is R itself"}')
    return ok5, ok6


def main():
    global GATE_SE
    ap = argparse.ArgumentParser()
    ap.add_argument('tars', nargs='+')
    ap.add_argument('--meta-dir', required=True)
    ap.add_argument('--out', default='results/arb1')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--eval-v', action='store_true', help='evaluate on V -- done only if the cross-validation gate is passed')
    ap.add_argument('--gate-se', type=float, default=GATE_SE, help='standard errors required by both parts of the gate (2.5 at the first of two looks, 2 otherwise)')
    ap.add_argument('--outside', help='text file of sequence keys; the version is also reported on the held-out sequences NOT listed in it')
    a = ap.parse_args()
    GATE_SE = a.gate_se
    runs = {}
    for t in a.tars:
        runs.update(S.runs_in(t))
    with ProcessPoolExecutor(a.workers) as ex:
        seqs = list(ex.map(one, [(k, p, m, a.meta_dir) for k, (p, m) in sorted(runs.items())], chunksize=2))
    train = [s for s in seqs if s['pick'] != 'V']; V = [s for s in seqs if s['pick'] == 'V']
    picks = sorted({s['pick'] for s in train})
    names = train[0]['names']
    lead = np.mean([s['leader'] for s in train]); clus = np.mean([s['cluster'] for s in train])
    print('DIRECTION B -- ARBITER. Trained on LaSOT TRAINING sequences only. Diagnostic, not a benchmark result.')
    print(f'training sequences: {len(train)} ({ {p: sum(1 for s in train if s["pick"] == p) for p in picks} }); rows on frames with more than one cluster: {sum(len(s["R"]) for s in train)}')
    print(f'D {lead:.4f}; cluster-level bound of {" + ".join(AF.GROUP)} {clus:.4f} ({(clus - lead) * 100:+.2f} points); columns by level: { {l: len(names[l]) for l in names} }; small model: {len(AF.SMALL)}')
    cv = cross_validate(train, names)
    print(f'\n== cross-validation, {FOLDS} folds by class: gain over D on held-out sequences (paired s.e.), share of their cluster-level bound')
    res = {}
    for m in MODELS:
        for p in POLICIES:
            res[(m, p)] = line(f'{m} | {pname(p)}', [cv[m][p][s['key']] for s in train], train)
    use, pol, best, diff, dse = choose(cv, train)
    g, se, share = res[(use, pol)]
    ok_d = bool(share >= GATE_SHARE and g > GATE_SE * se)
    print(f'\n   best output of level 4: {pname(best["level 4"])}; of the small model: {pname(best["small"])}; level 4 minus small, paired: {diff * 100:+.2f} ({dse * 100:.2f})')
    print(f'   VERSION (the small model unless level 4 beats it by more than one s.e.): {use} | {pname(pol)}')
    print(f'   GATE (i) against D (>= {GATE_SHARE:.0%} of the bound and > {GATE_SE:g} s.e.): {share:.1%}, {g / se if se > 0 else float("nan"):.1f} s.e. -> {"passed" if ok_d else "not passed"}')
    print('   second baseline, the same held-out training sequences:')
    line('R as the output (no training)', [s['r_value'] for s in train], train)
    rd, rse = against_r(f'{use} | {pname(pol)}', [cv[use][pol][s['key']] for s in train], train)
    ok_r = bool(rd > 0 and rd > GATE_SE * rse)
    ok = ok_d and ok_r
    print(f'   GATE (ii) against R (paired difference > 0 and > {GATE_SE:g} s.e.): {rd * 100:+.2f}, {rd / rse if rse > 0 else float("nan"):.1f} s.e. -> {"passed" if ok_r else "not passed"}')
    why = ' and '.join(x for x, bad in (('part (i), against D', not ok_d), ('part (ii), against R', not ok_r)) if bad)
    print(f'   GATE: {"PASSED" if ok else "NOT PASSED (" + why + "): do not evaluate on V"}')
    if a.outside:                                                      # sequences whose videos were not used when the configurations were first compared
        seen = set(Path(a.outside).read_text().split())
        new = [s for s in train if s['key'] not in seen]
        print(f'   held-out sequences NOT in {Path(a.outside).name} ({len(new)} of {len(train)}):')
        if len(new) > 1:
            line(f'   {use} | {pname(pol)}', [cv[use][pol][s['key']] for s in new], new)
            against_r(f'   {use} | {pname(pol)}', [cv[use][pol][s['key']] for s in new], new)
            line('   R as the output (no training)', [s['r_value'] for s in new], new)
    for pk in (picks if len(picks) > 1 else []):
        sub = [s for s in train if s['pick'] == pk]
        if sub:
            print(f'   pick {pk} ({len(sub)} sequences):')
            line(f'   {use} | {pname(pol)}', [cv[use][pol][s['key']] for s in sub], sub)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'gate_passed': ok, 'gate_against_d': ok_d, 'gate_against_r': ok_r, 'model': use, 'policy': list(pol), 'r_minus_d_training': float(np.mean([s['r_value'] - s['leader'] for s in train])),
               'version_minus_r_cv': [rd, rse], 'cv': {f'{m}|{pname(p)}': [float(x) for x in res[(m, p)]] for m in MODELS for p in POLICIES},
               'per_sequence': {s['key']: {'pick': s['pick'], 'leader': s['leader'], 'cluster': s['cluster'], 'r_value': s['r_value'], **{f'{m}|{pname(p)}': cv[m][p][s['key']] for m in MODELS for p in POLICIES}} for s in train}},
              open(str(out) + '-cv.json', 'w'), indent=1)
    if not a.eval_v:
        print('\n(V was not evaluated: --eval-v not given)')
        return 0
    if not ok:
        print('\nV IS NOT EVALUATED: the cross-validation gate was not passed.')
        return 0
    if not V:
        print('\nno V sequence among the given files')
        return 0
    print(f'\n== V ({len(V)} sequences; one evaluation of the version fixed above; the other models are printed as controls at the same output, not as alternatives)')
    chosen_vals = None
    for m in MODELS:
        model, nrows = fit(train, m, names)
        vals = [apply(model, s, m, names)[pol] for s in V]
        line(f'{m} | {pname(pol)}' + (' <- the version' if m == use else ''), vals, V)
        if m == use:
            chosen_vals = vals
            pickle.dump({'model': model, 'kind': m, 'names': names[4], 'policy': pol, 'rows': nrows}, open(str(out) + '-version.pkl', 'wb'))
    line('bound: cluster level (GT)', [s['cluster'] for s in V], V)
    line('R as the output (no training)', [s['r_value'] for s in V], V)
    against_r(f'{use} | {pname(pol)}', chosen_vals, V)
    if len(V) == 45:
        v_readings(V, chosen_vals, f'{use} | {pname(pol)}')
    else:
        print(f'\n   READINGS 5 and 6 need all 45 sequences of V; {len(V)} are here -> no verdict')
    return 0


if __name__ == '__main__':
    sys.exit(main())
