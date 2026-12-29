#!/usr/bin/env python3
"""Online SENTRY-led tracker with direction B's selector (整体中部分 window, 2026-11-21). DIAGNOSTIC -- not a benchmark result.

One job, three processes on one GPU:
  SENTRY worker   SENTRY-D4S through the baseline wrapper, unchanged (sl_worker_sentry.py)
  branch worker   DAM4SAM with the branches D S M N R A, mb_runner.py mode mb_v1, unchanged (sl_worker_mb.py)
  this process    per frame: tells both workers to track the frame, receives SENTRY's mask and the branch record of that
                  frame, and lets sl_selector.OnlineSelector (direction B's feature code, the fixed version, the "frame" rule
                  and the three conditions of reading 7) decide whether the frame's output is SENTRY's box or a branch's box.
                  The output line of frame t is written before either worker is told to read frame t + 1.
The two trackers are separate processes because each ships its own package named sam2 and checks where it was imported from.
Neither worker receives anything but "track the next frame": the selector's decision never reaches a tracker's memory.
No ground truth: the manifest has none, and the metadata file the branch worker is given holds the prompt box only.

Written to <out>/: boxes.txt (frame 0 = the prompt box; the box of the chosen source, its last box when it outputs nothing),
src.txt (SENTRY or D S M N R per frame), sentry-rects.txt (SENTRY's mask rectangles), frames.jsonl, summary.json, and the two
workers' own result folders sentry/result and mb/result (the latter is a complete mb_v1 record).

usage: python3 -B sl_online.py --config mars-config.json --manifest K.json --out DIR [--standalone]
  --standalone  instead: run the two original commands (runner.py SENTRY-D4S, launch.py mb_v1) one after the other, for the
                comparison "does running them side by side change either of them"
"""
from __future__ import annotations

import argparse, json, os, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

# The selector's libraries start one thread per core by default (192 on mars). On a machine whose cores are busy with other
# users' jobs one prediction then takes seconds instead of 0.06 s (measured 2026-11-21); four threads are enough.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sl_ipc  # noqa: E402
import sl_selector as SS  # noqa: E402

VERSION_SHA = '2c83ffb684429cdada7246668c4f7efc01ba616b3a2f4d2becf5d4e1173d322f'
COMMON_ENV = dict(PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                  MKL_NUM_THREADS='4', MPLBACKEND='Agg', CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES') or '0')


def worker_env(cfg, rundir, which):
    env = {k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}
    env.update(COMMON_ENV, NUMBA_CACHE_DIR=str(rundir / 'numba-cache'), MPLCONFIGDIR=str(rundir / 'mpl-cache'))
    if which == 'sentry':                                              # as the baseline / oracle runs of SENTRY-D4S on this machine
        env.update(PYTHONPATH=cfg['sentry_pythonpath'], TORCH_HOME=cfg['torch_home'], PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                   SL_RUNNER_DIR=cfg['runner_dir'])
    else:                                                              # as tools/run_tasks.py runs mb_v1
        env.update(DAM4SAM_DIR=cfg['dam4sam_dir'], SL_MB_CODE=cfg['mb_code'])
    return env


def prepare(cfg, manifest_path, rundir, which):
    man = json.loads(Path(manifest_path).read_text())
    key = man['key']
    rundir.mkdir(parents=True)
    (rundir / f'{key}.json').write_text(Path(manifest_path).read_text())
    (rundir / man['package']['path']).symlink_to(Path(cfg['packages']) / man['package']['path'])
    (rundir / 'sam2.1_hiera_large.pt').symlink_to(cfg['checkpoint'])
    if which == 'mb':                                                  # the prompt box and nothing else
        n = man['frame_count']
        (rundir / f'{key}.meta.json').write_text(json.dumps({'key': key, 'dataset': man['dataset'], 'frame_count': n,
                                                             'groundtruth_xywh': [man['init_bbox_xywh']] + [None] * (n - 1),
                                                             'note': 'prompt box only; no ground truth after frame 0'}))
    return man


def command(cfg, key, which, stepped):
    if which == 'sentry':
        script = str(HERE / 'sl_worker_sentry.py') if stepped else str(Path(cfg['runner_dir']) / 'runner.py')
        return [cfg['python'], '-u', '-B', script, '--manifest', f'{key}.json', '--model', 'SENTRY-D4S', '--output', 'result']
    script = str(HERE / 'sl_worker_mb.py') if stepped else str(Path(cfg['mb_code']) / 'launch.py')
    return [cfg['python'], '-u', '-B', script, '--manifest', f'{key}.json', '--metadata', f'{key}.meta.json', '--model', 'DAM4SAM', '--mode', 'mb_v1',
            '--output', 'result']


class GpuWatch(threading.Thread):
    """peak GPU memory per process and for the whole card, sampled with nvidia-smi"""

    def __init__(self, pids):
        super().__init__(daemon=True)
        self.pids, self.peak, self.peak_sum, self.peak_card, self.stop = dict(pids), {k: 0 for k in pids}, 0, 0, False

    def run(self):
        while not self.stop:
            try:
                apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, timeout=20).stdout
                use = {int(a.split(',')[0]): int(a.split(',')[1]) for a in apps.splitlines() if a.strip()}
                cur = {k: use.get(p, 0) for k, p in self.pids.items()}
                for k, v in cur.items():
                    self.peak[k] = max(self.peak[k], v)
                self.peak_sum = max(self.peak_sum, sum(cur.values()))
                card = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.split()
                self.peak_card = max(self.peak_card, int(card[0]) if card else 0)
            except Exception:
                pass
            time.sleep(2)


def wait(ch, proc, name, seconds):
    t0 = time.monotonic()
    while not ch.poll(1.0):
        if proc.poll() is not None and not ch.poll(0.2):
            raise RuntimeError(f'the {name} worker ended (exit code {proc.returncode}) without answering; see its worker.log')
        if time.monotonic() - t0 > seconds:
            raise RuntimeError(f'the {name} worker did not answer within {seconds} s')
    return ch.recv()


def start_worker(cfg, man, rundir, which):
    to_w, from_w = os.pipe(), os.pipe()                                # controller -> worker, worker -> controller
    env = worker_env(cfg, rundir, which)
    env.update(SL_FD_IN=str(to_w[0]), SL_FD_OUT=str(from_w[1]))
    log = (rundir / 'worker.log').open('w')
    proc = subprocess.Popen(command(cfg, man['key'], which, True), cwd=rundir, env=env, stdout=log, stderr=subprocess.STDOUT,
                            pass_fds=(to_w[0], from_w[1]), start_new_session=True)
    os.close(to_w[0]); os.close(from_w[1])
    return proc, sl_ipc.Channel(from_w[0], to_w[1])


def run_online(cfg, manifest_path, out):
    out.mkdir(parents=True)
    man = prepare(cfg, manifest_path, out / 'sentry', 'sentry')
    prepare(cfg, manifest_path, out / 'mb', 'mb')
    key, n = man['key'], man['frame_count']
    ps, cs = start_worker(cfg, man, out / 'sentry', 'sentry')
    pm, cm = start_worker(cfg, man, out / 'mb', 'mb')
    watch = GpuWatch({'sentry': ps.pid, 'mb': pm.pid}); watch.start()
    sel, rows = None, []
    started = datetime.now(timezone.utc).isoformat()
    try:
        with (out / 'boxes.txt').open('x') as fb, (out / 'src.txt').open('x') as fs, (out / 'sentry-rects.txt').open('x') as fr, (out / 'frames.jsonl').open('x') as fj:
            for i in range(n):
                t0 = time.perf_counter()
                cs.send({'go': i}); cm.send({'go': i})
                s_msg, _ = wait(cs, ps, 'SENTRY', 1800 if i == 0 else 600)
                m_msg, m_arr = wait(cm, pm, 'branch', 1800 if i == 0 else 600)
                t1 = time.perf_counter()
                assert s_msg.get('frame') == i and m_msg.get('frame') == i, (s_msg.get('frame'), m_msg.get('frame'), s_msg.get('exit'), m_msg.get('exit'))
                if i == 0:
                    sel = SS.OnlineSelector(cfg['dirb'], cfg['version'], key, man['image_size'], man['init_bbox_xywh'], m_msg['codes'],
                                            m_msg['scal_names'], m_msg['pair_names'], version_sha=VERSION_SHA)
                    dec = sel.start(d_mask_text=m_msg['masks']['D'])
                    rect = list(sel.first)
                else:
                    rect = [float(v) for v in sel._stats(s_msg['mask'])[3]]   # the mask rectangle, as direction B reads archived runs
                    dec = sel.step(i, m_arr['scal'], m_arr['pair'], m_msg['agree'], m_msg['drm'],
                                   {k[4:]: v for k, v in m_arr.items() if k.startswith('vec_')}, rect, masks=m_msg['masks'], ptr0=m_arr.get('ptr0'))
                fb.write(','.join(f'{x:.10g}' for x in dec['box']) + '\n'); fs.write(dec['src'] + '\n')
                fr.write(','.join(f'{x:.10g}' for x in rect) + '\n')
                t2 = time.perf_counter()
                row = {**dec, 'sentry_source': s_msg.get('source'), 'sec_wall': t2 - t0, 'sec_wait': t1 - t0, 'sec_select': t2 - t1, 'sec_sentry': s_msg['sec'],
                       'sec_mb': m_msg['sec'], 'sec_mb_record': m_msg['sec_record'], 'mb_hook_errors': m_msg['hook_errors']}
                fj.write(json.dumps(row) + '\n')
                rows.append(row)
                if (i + 1) % 100 == 0:
                    fb.flush(); fs.flush(); fr.flush(); fj.flush()
                    print(f'FRAME {i + 1} / {n}: {np.mean([r["sec_wall"] for r in rows[-100:]]):.3f} s per frame', flush=True)
        cs.send({'finish': True}); cm.send({'finish': True})
        ends = {'sentry': wait(cs, ps, 'SENTRY', 600)[0], 'mb': wait(cm, pm, 'branch', 600)[0]}
        codes = {'sentry': ps.wait(600), 'mb': pm.wait(600)}
    finally:
        watch.stop = True
        for p in (ps, pm):
            if p.poll() is None:
                p.terminate()
    body = rows[1:]
    mean = lambda k, rs=body: float(np.mean([r[k] for r in rs])) if rs else float('nan')
    multi = [r for r in body if r['multi']]
    summary = {'not_a_benchmark_result': True, 'key': key, 'frames': n, 'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
               'version_sha256': VERSION_SHA, 'version': {'kind': sel.kind, 'policy': list(sel.policy)},
               'worker_exit_codes': codes, 'worker_end_messages': ends,
               'frames_with_more_than_one_cluster': len(multi), 'frames_output_from_a_branch': sum(r['src'] != 'SENTRY' for r in rows),
               'by_source': {s: sum(r['src'] == s for r in rows) for s in ['SENTRY'] + sel.group},
               'seconds_per_frame': {'wall': mean('sec_wall'), 'waiting_for_both_trackers': mean('sec_wait'), 'selector_all_frames': mean('sec_select'),
                                     'selector_on_frames_with_more_than_one_cluster': mean('sec_select', multi), 'selector_max': max((r['sec_select'] for r in body), default=0.0),
                                     'sentry_own': mean('sec_sentry'), 'branches_own': mean('sec_mb'), 'branches_record': mean('sec_mb_record'),
                                     'first_frame_wall': rows[0]['sec_wall'], 'note': 'frame 0 (model construction) excluded from the means'},
               'gpu_memory_mib_nvidia_smi_peak': {'sentry_process': watch.peak['sentry'], 'branch_process': watch.peak['mb'], 'both': watch.peak_sum,
                                                  'whole_card_including_other_users': watch.peak_card},
               'mb_hook_errors': rows[-1]['mb_hook_errors'],
               'code_sha256': {p.name: SS.sha(p) for p in sorted(HERE.glob('sl_*.py'))}}
    for which in ('sentry', 'mb'):
        v = out / which / 'result' / 'verification.json'
        if v.is_file():
            r = json.loads(v.read_text())
            summary[which + '_verification'] = {k: r.get(k) for k in ('status', 'frames_tracked', 'runtime', 'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'error')}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary['seconds_per_frame'], indent=1)); print(json.dumps(summary['gpu_memory_mib_nvidia_smi_peak']))
    ok = codes == {'sentry': 0, 'mb': 0}
    print('ONLINE RUN COMPLETE' if ok else f'ONLINE RUN: WORKER EXIT CODES {codes}')
    return 0 if ok else 1


def run_standalone(cfg, manifest_path, out):
    out.mkdir(parents=True)
    res = {}
    for which in ('sentry', 'mb'):
        rundir = out / which
        man = prepare(cfg, manifest_path, rundir, which)
        with (rundir / 'worker.log').open('w') as log:
            proc = subprocess.Popen(command(cfg, man['key'], which, False), cwd=rundir, env=worker_env(cfg, rundir, which), stdout=log, stderr=subprocess.STDOUT)
            watch = GpuWatch({which: proc.pid}); watch.start()
            t0 = time.monotonic(); code = proc.wait(); watch.stop = True
        res[which] = {'exit_code': code, 'seconds': time.monotonic() - t0, 'frames': man['frame_count'], 'gpu_memory_mib_nvidia_smi_peak': watch.peak[which]}
        print(which, res[which], flush=True)
    (out / 'summary.json').write_text(json.dumps(res, indent=1) + '\n')
    return 0 if all(r['exit_code'] == 0 for r in res.values()) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--standalone', action='store_true')
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    key = json.loads(Path(a.manifest).read_text())['key']
    assert key.startswith('LaSOT_train__') or cfg.get('allow_other_sequences') is True, 'test runs are for LaSOT training sequences only'
    return (run_standalone if a.standalone else run_online)(cfg, a.manifest, Path(a.out).resolve())


if __name__ == '__main__':
    sys.exit(main())
