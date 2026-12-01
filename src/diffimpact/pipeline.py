#!/usr/bin/env python3
"""새 녹음 → 동기화 확인 → 착지 추출 → 세트 구성 → DiffImpact 학습(시드 여러 개) → 평가 → (선택) RL 표 내보내기를 한 번에.

입력 녹음 형식은 기존과 같다: <data-root>/<폴더>/<녹화>.npz (실로봇 lowstate + 오디오, 선택: <녹화>_sim.npz).

  python3 pipeline.py --data-root /home/minseok/capstone/data --datasets 1126_raw:normal --name 1126
  python3 pipeline.py ... --amp-modes phys phys_learned phys_full --seeds 0 1 2 --parallel 2 --export
  python3 pipeline.py ... --dry-run          # 실행할 명령만 출력
  python3 pipeline.py ... --skip-extract     # 데이터는 그대로 두고 학습부터
  python3 pipeline.py ... --export --iteration iter1 --iter-parent iter0 --iter-note "저소음 정책 녹음 추가"
                                              # 반복 체크포인트 iterations/iter1/ (예측 범위·지표·RL 표) + iterations/history

단계와 출력:
  1. 착지 추출 (지연 0)        data/touchdown_<name>/  (extract_touchdowns.py → make_pairs.py)
  2. 동기화 점검               data/touchdown_<name>/sync/audio_lags.json (sync_audio.py, 기준 = real_sim 학습 데이터)
     --sync apply 이고 |지연| 최대가 --sync-tol 을 넘으면 녹화별 지연을 적용해 1 을 다시 실행
  3. 검증 녹화 선택             --val-trials 가 없으면 자동: 폴더·속도(녹화 이름의 마지막 '_숫자' 앞)별 마지막 녹화 1개
                               (그 묶음에 녹화가 1개뿐이면 학습에 둠)
  4. 학습                      runs/<name>_<amp>_s<seed>/  (train_diffimpact.py, 배경 소음 = 새 녹음의 착지 전 구간)
  5. 평가                      학습 스크립트의 검증 지표 + check_directions.py + (선택) --external 데이터에 eval_external.py
  6. 내보내기 (--export)        runs/pipeline_<name>/<amp>_ensemble.pt + validate_noise_model.py
                               (go2_noise_aware 의 표는 덮어쓰지 않는다. 쓰려면 직접 복사)
  요약: runs/pipeline_<name>/summary.md, summary.json
"""
import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
REF_PAIRS = HERE / 'data/touchdown_w100_200hz/pairs_real.csv'
REF_ROOT = HERE.parent / 'sim_to_real_data'
MOTOR_NOISE = HERE / 'data/motor_noise/noise_chunks.npz'
AMP_ARGS = {                                           # 충돌 물리 법칙만 (1차식 모드 제거됨)
    'phys': ['--feature-set', 'kin_body_imp', '--amp-mode', 'phys'],                          # α=1, β=0.2 고정 (RL 기본 표와 같음)
    'phys_learned': ['--feature-set', 'kin_body_imp', '--amp-mode', 'phys', '--learn-exponents'],  # α, β 다리별 학습
    'phys_full': ['--feature-set', 'kin_body_imp_meff', '--amp-mode', 'phys_full'],          # Hertz 전체 식 (m_eff, R, E*), RL 표 미지원
}


def run(cmd, dry, log=None, cwd=HERE):
    print('$', ' '.join(shlex.quote(str(c)) for c in cmd), flush=True)
    if dry:
        return 0
    if log is None:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd)
    else:
        with open(log, 'w') as fh:
            r = subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        script = next((str(c) for c in cmd if str(c).endswith('.py')), str(cmd[0]))
        raise SystemExit(f'실패 (코드 {r.returncode}): {script}' + (f' — 로그 {log}' if log else ''))
    return r.returncode


def extract(a, data_dir, lag_file=None):
    cmd = [PY, '-W', 'ignore', 'extract_touchdowns.py', '--data-root', a.data_root, '--out', data_dir,
           '--datasets', *a.datasets, '--real-rate', str(a.real_rate), '--bounce-gap', str(a.bounce_gap)]
    if lag_file:
        cmd += ['--audio-lag-file', lag_file]
    run(cmd, a.dry_run)
    run([PY, '-W', 'ignore', 'make_pairs.py', '--dir', data_dir], a.dry_run)


def sync(a, data_dir):
    out = data_dir / 'sync'
    run([PY, '-W', 'ignore', 'sync_audio.py', '--data-root', a.data_root, '--datasets', *a.datasets,
         '--pairs', data_dir / 'pairs_real.csv', '--ref-root', a.ref_root, '--ref-pairs', a.ref_pairs, '--out', out],
        a.dry_run)
    if a.dry_run:
        return out / 'audio_lags.json', 0.0
    lags = json.loads((out / 'audio_lags.json').read_text())
    worst = max((abs(v) for v in lags.values()), default=0.0)
    vals = sorted(lags.values())
    print(f'동기 지연: 녹화 {len(vals)}개, 중앙값 {vals[len(vals) // 2] * 1e3:+.1f} ms, 최대 |지연| {worst * 1e3:.1f} ms '
          f'(그림 {out / "audio_sync.png"})', flush=True)
    return out / 'audio_lags.json', worst


def auto_val_trials(data_dir):
    import numpy as np
    z = np.load(data_dir / 'pairs_real.npz', allow_pickle=True)
    recs = sorted(set(zip(z['dataset'].astype(str), z['trial'].astype(str))))
    groups = defaultdict(list)
    for ds, tr in recs:
        groups[(ds, re.sub(r'_v?\d+$', '', tr))].append((ds, tr))
    return [sorted(v)[-1] for v in groups.values() if len(v) >= 2]


def train(a, data_dir, val_trials, out_dir):
    jobs = []
    for amp in a.amp_modes:
        for s in a.seeds:
            rd = HERE / 'runs' / f'{a.name}_{amp}_s{s}'
            cmd = [PY, '-W', 'ignore', 'train_diffimpact.py', '--out', rd, '--data', data_dir, '--seed', str(s),
                   *AMP_ARGS[amp],
                   '--noise-data', a.noise_data or (data_dir / 'pairs_real.npz'), '--motor-noise', a.motor_noise,
                   '--steps-free', str(a.steps_free), '--steps-feat', str(a.steps_feat),
                   '--val-trials', *[f'{d}/{t}' for d, t in val_trials]]
            if a.post_ms:
                cmd += ['--post-ms', str(a.post_ms)]
            jobs.append((amp, s, rd, cmd))
    procs, done = [], []
    t0 = time.time()
    while jobs or procs:
        while jobs and len(procs) < a.parallel:
            amp, s, rd, cmd = jobs.pop(0)
            print('$', ' '.join(shlex.quote(str(c)) for c in cmd), flush=True)
            if a.dry_run:
                done.append((amp, s, rd)); continue
            rd.mkdir(parents=True, exist_ok=True)
            fh = open(rd / 'train.log', 'w')
            procs.append((subprocess.Popen([str(c) for c in cmd], cwd=HERE, stdout=fh, stderr=subprocess.STDOUT), fh, amp, s, rd))
        for p in list(procs):
            if p[0].poll() is not None:
                p[1].close(); procs.remove(p)
                ok = p[0].returncode == 0 and (p[4] / 'metrics.json').exists()
                print(f'  학습 {"완료" if ok else "실패"}: {p[4].name} ({(time.time() - t0) / 60:.1f}분)', flush=True)
                if not ok:
                    raise SystemExit(f'학습 실패 — 로그 {p[4] / "train.log"}')
                done.append((p[2], p[3], p[4]))
        if procs:
            time.sleep(10)
    return done


def summarize(a, runs, val_trials, out_dir, extra):
    import numpy as np
    rows = []
    for amp, s, rd in runs:
        m = json.loads((rd / 'metrics.json').read_text())
        rm = m.get('reward_metric', {}).get('A80', {})
        row = dict(run=rd.name, amp=amp, seed=s, n_train=m['n_train'], n_val=m['n_val'],
                   val_mae_db=rm.get('val_mae_db'), val_bias_db=rm.get('val_bias_db'),
                   within_spearman=rm.get('within_spearman_model_expected_impact'),
                   within_spearman_quietpaw=rm.get('within_spearman_quietpaw'))
        ph = m['learned'].get('phys')
        if ph:
            row.update(alpha=ph['alpha'], beta=ph['beta'],
                       a0_over_m={k: float(np.exp(v)) for k, v in ph['logA0_minus_logm'].items()})
        row['tau0_ms'] = m['learned']['tau_ms']
        rows.append(row)
    summ = dict(name=a.name, datasets=a.datasets, val_trials=val_trials, runs=rows, **extra)
    (out_dir / 'summary.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False))

    f = lambda v: '–' if v is None else (f'{v:.2f}' if isinstance(v, float) else str(v))  # noqa: E731
    lines = [f'# DiffImpact 파이프라인: {a.name}', '',
             f'- 데이터: `{a.data_root}` {" ".join(a.datasets)} → `data/touchdown_{a.name}/`',
             f'- 학습 {rows[0]["n_train"]}세트 / 검증 {rows[0]["n_val"]}세트, 검증 녹화: ' + ', '.join(f'{d}/{t}' for d, t in val_trials),
             f'- 동기 지연 최대 |지연|: {f(extra.get("sync_worst_ms"))} ms ({extra.get("sync_action", "")})', '',
             '## 검증 (A-가중 0~80 ms)', '', '| 실행 | MAE [dB] | 편향 [dB] | 녹화 내 순위 상관 | QuietPaw |', '|---|---|---|---|---|']
    for r in rows:
        lines.append(f'| {r["run"]} | {f(r["val_mae_db"])} | {f(r["val_bias_db"])} | {f(r["within_spearman"])} | {f(r["within_spearman_quietpaw"])} |')
    ph = [r for r in rows if 'alpha' in r]
    if ph:
        legs = list(ph[0]['alpha'])
        lines += ['', '## 물리 상수 (phys, 시드 평균 ± 표준편차)', '', '| 상수 | ' + ' | '.join(legs) + ' | 이론 |', '|---|' + '---|' * (len(legs) + 1)]
        for k, th in (('alpha', '1'), ('beta', '0.2'), ('a0_over_m', '–'), ('tau0_ms', '–')):
            vals = np.array([[r[k][l] for l in legs] for r in ph])
            lines.append(f'| {k} | ' + ' | '.join(f'{vals[:, i].mean():.2f}±{vals[:, i].std():.2f}' for i in range(len(legs))) + f' | {th} |')
    for k, v in extra.items():
        if k.startswith('external:'):
            lines += ['', f'## 외부 데이터 {k[9:]}', '', '| 실행 | MAE | 편향 | 녹화 내 순위 상관 |', '|---|---|---|---|']
            for amp, e in v.items():
                lines.append(f'| {amp} | {f(e["A80_mae_db"])} | {f(e["A80_bias_db"])} | {f(e["within"])} |')
    if 'directions' in extra:
        lines += ['', f'## 방향 점검: {extra["directions"]}']
    if 'export' in extra:
        lines += ['', '## RL 표', ''] + [f'- {amp}: `{p}`' for amp, p in extra['export'].items()]
    (out_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-root', type=Path, required=True, help='녹음 폴더들의 상위 폴더')
    p.add_argument('--datasets', nargs='+', required=True, help='폴더:보행종류 (예: 1126_raw:normal)')
    p.add_argument('--name', required=True, help='출력 이름 (data/touchdown_<name>, runs/<name>_<amp>_s<seed>)')
    p.add_argument('--amp-modes', nargs='+', choices=sorted(AMP_ARGS), default=['phys'])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--parallel', type=int, default=2, help='동시에 돌릴 학습 수 (RTX 2060 기준 2)')
    p.add_argument('--val-trials', nargs='*', default=None, help='"폴더/녹화" 목록. 없으면 자동 선택')
    p.add_argument('--sync', choices=('check', 'apply', 'off'), default='check',
                   help='check: 지연만 보고, apply: --sync-tol 을 넘으면 녹화별 지연 적용 후 재추출')
    p.add_argument('--sync-tol', type=float, default=3.0, help='[ms]')
    p.add_argument('--ref-root', type=Path, default=REF_ROOT, help='동기 기준 녹음 (real_sim)')
    p.add_argument('--ref-pairs', type=Path, default=REF_PAIRS)
    p.add_argument('--bounce-gap', type=float, default=0.0, help='착지 직후 튐 묶기 [s] (sport mode 0.03)')
    p.add_argument('--post-ms', type=float, default=None, help='착지 후 이 시간까지만 학습 (재접촉 제외용, 예: 30)')
    p.add_argument('--real-rate', type=float, default=200)
    p.add_argument('--noise-data', type=Path, default=None, help='배경 소음 추정용 pairs (기본: 새 데이터)')
    p.add_argument('--motor-noise', type=Path, default=MOTOR_NOISE)
    p.add_argument('--steps-free', type=int, default=3000)
    p.add_argument('--steps-feat', type=int, default=2000)
    p.add_argument('--external', nargs='*', type=Path, default=[], help='추가 평가할 데이터 폴더 (pairs_real.npz 있는 곳)')
    p.add_argument('--export', action='store_true', help='모드별 앙상블을 RL 표로 내보내고 검증')
    p.add_argument('--skip-extract', action='store_true')
    p.add_argument('--skip-train', action='store_true', help='runs/<name>_* 이 이미 있으면 평가만')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--iteration', default=None, help='반복 체크포인트 이름 (iterations/<이름>/, --export 필요). 예: iter1')
    p.add_argument('--iter-parent', default=None, help='이전 반복 이름 (예: iter0)')
    p.add_argument('--iter-note', default='', help='반복 메모 (예: "qpace·quiet 정책 녹음 7개 추가")')
    a = p.parse_args()

    data_dir = HERE / 'data' / f'touchdown_{a.name}'
    out_dir = HERE / 'runs' / f'pipeline_{a.name}'
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {}

    if not a.skip_extract:
        print('\n== 1. 착지 추출 (지연 0)', flush=True)
        extract(a, data_dir)
        if a.sync != 'off':
            print('\n== 2. 동기화 점검', flush=True)
            lag_file, worst = sync(a, data_dir)
            extra['sync_worst_ms'] = worst * 1e3
            if a.sync == 'apply' and worst * 1e3 > a.sync_tol:
                print(f'   |지연| {worst * 1e3:.1f} ms > {a.sync_tol} ms → 녹화별 지연 적용 후 재추출', flush=True)
                extract(a, data_dir, lag_file)
                extra['sync_action'] = 'applied'
            else:
                extra['sync_action'] = 'not applied' + (' (check only)' if a.sync == 'check' and worst * 1e3 > a.sync_tol else '')
                if a.sync == 'check' and worst * 1e3 > a.sync_tol:
                    print(f'   주의: |지연| {worst * 1e3:.1f} ms > {a.sync_tol} ms. 그림을 확인하고 필요하면 --sync apply', flush=True)

    val = [tuple(v.split('/', 1)) for v in a.val_trials] if a.val_trials else (
        [] if a.dry_run else auto_val_trials(data_dir))
    print(f'\n== 3. 검증 녹화 ({len(val)}개): ' + ', '.join(f'{d}/{t}' for d, t in val), flush=True)
    if not val and not a.dry_run:
        raise SystemExit('검증 녹화가 없습니다. --val-trials 로 지정하세요.')

    print('\n== 4. 학습', flush=True)
    if a.skip_train:
        runs = [(amp, s, HERE / 'runs' / f'{a.name}_{amp}_s{s}') for amp in a.amp_modes for s in a.seeds]
    else:
        runs = train(a, data_dir, val, out_dir)
    if a.dry_run:
        return

    print('\n== 5. 평가', flush=True)
    by_amp = defaultdict(list)
    for amp, s, rd in runs:
        by_amp[amp].append(rd)
    run([PY, '-W', 'ignore', 'check_directions.py', '--name', f'pipeline_{a.name}', *[r for v in by_amp.values() for r in v]],
        False, log=out_dir / 'directions.log')
    txt = (out_dir / 'directions.log').read_text()
    extra['directions'] = 'PASS' if 'PASS' in txt and 'FAIL' not in txt else 'FAIL (directions.log 확인)'
    for ext in a.external:
        res = {}
        for amp, rds in by_amp.items():
            nm = f'{a.name}_{amp}'
            cmd = [PY, '-W', 'ignore', 'eval_external.py', '--data', ext, '--name', nm, '--clip',
                   '--out-name', f'eval_{nm}', *rds, '--no-clip', 'foot_vz_pre', 'body_vz_pre']
            if amp == 'phys_full':
                cmd += ['m_eff']
            run(cmd, False, log=out_dir / f'external_{ext.name}_{amp}.log')
            e = json.loads((ext / f'eval_{nm}' / 'external_summary.json').read_text())['ensemble']
            w = e['within_rec_spearman']
            res[amp] = dict(A80_mae_db=e['A80_mae_db'], A80_bias_db=e['A80_bias_db'], within=w[1] if isinstance(w, list) else w)
        extra[f'external:{ext}'] = res

    if a.export:
        print('\n== 6. RL 표 내보내기', flush=True)
        extra['export'] = {}
        for amp, rds in by_amp.items():
            if amp == 'phys_full':
                print('   phys_full 은 RL 표 미지원 (m_eff 계산 필요) — 건너뜀', flush=True)
                continue
            tab = out_dir / f'{amp}_ensemble.pt'
            run([PY, '-W', 'ignore', 'export_noise_model.py', *rds, '--out', tab], False, log=out_dir / f'export_{amp}.log')
            run([PY, '-W', 'ignore', 'validate_noise_model.py', *rds, '--table', tab, '--data', data_dir / 'pairs_real.npz'],
                False, log=out_dir / f'validate_{amp}.log')
            ok = 'PASS' in (out_dir / f'validate_{amp}.log').read_text()
            extra['export'][amp] = f'{tab} (검증 {"PASS" if ok else "FAIL"})'

    print('\n== 요약', flush=True)
    summarize(a, runs, val, out_dir, extra)

    if a.iteration:
        amp = next((m for m in a.amp_modes if m != 'phys_full'), None)
        if not a.export or amp is None:
            print('   --iteration 은 --export 와 RL 표를 만드는 모드가 필요합니다 — 반복 체크포인트 건너뜀', flush=True)
        else:
            print(f'\n== 7. 반복 체크포인트: iterations/{a.iteration}/', flush=True)
            cmd = [PY, '-W', 'ignore', 'iteration.py', 'snapshot', '--name', a.iteration, '--runs', *by_amp[amp],
                   '--data', data_dir, '--table', out_dir / f'{amp}_ensemble.pt',
                   '--pipeline-summary', out_dir / 'summary.json', '--note', a.iter_note or f'pipeline {a.name} ({amp})']
            if a.iter_parent:
                cmd += ['--parent', a.iter_parent]
            run(cmd, False, log=out_dir / f'iteration_{a.iteration}.log')
            run([PY, '-W', 'ignore', 'iteration.py', 'report'], False, log=out_dir / 'iteration_report.log')
            print((HERE / 'iterations' / a.iteration / 'summary.md').read_text().split('## 지표')[0], flush=True)
    print(f'\n저장: {out_dir}/summary.md', flush=True)


if __name__ == '__main__':
    main()
