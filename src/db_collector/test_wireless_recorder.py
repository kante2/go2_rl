import json
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from wireless_recorder import FS, SCHEMA, Microphone, Recorder, estimate_leg_odometry, new_directory
from db_preprocessing.scripts.go2_kinematics import Go2Kinematics, LEGS


@pytest.mark.parametrize('end_button', ['START', 'SELECT'])
def test_button_intervals_save_audio_and_velocity(tmp_path, end_button):
    mic = Microphone(None, 'test')
    pcm = np.full(FS // 100, 1234, dtype='<i2').tobytes()
    common = dict(kind='go2_policy_command', model='model_34997.pt', start_limit=.5, vx_limit=.5,
                  condition=None, execute=False, checkpoint_sha256='abc', velocity=[.4, 0., 0.],
                  requested=[.5, 0., 0.], measured=[10.01, 123456, [.39, .01, .02], .2],
                  recording=True, take_id=1, transition=10., reason='START')
    try:
        with ThreadPoolExecutor(1) as writer:
            recorder = Recorder(tmp_path, mic, 'test', writer)
            # Pre-roll reaches the host before the first policy packet.
            for i in range(-10, 4):
                mic.on_pcm(10. + i / 100, pcm)
            recorder.receive(dict(common, monotonic=10.02, sequence=5))
            recorder.receive(dict(common, monotonic=10.01, sequence=4))  # late datagram
            for i in range(4, 24):
                mic.on_pcm(10. + i / 100, pcm)
            recorder.receive(dict(common, monotonic=10.16, sequence=6))  # stale measured velocity
            recorder.receive(dict(common, monotonic=10.18, sequence=7, measured=None, vx_limit=.55))
            recorder.receive(dict(common, monotonic=10.2, sequence=8, recording=False, transition=10.2,
                                  reason=end_button))
            recorder.receive(dict(common, monotonic=10.21, sequence=9, take_id=2, transition=10.21,
                                  measured=None))
            recorder.finish(10.22, 'controller exited')
    finally:
        mic.stop()
    first, second = sorted(tmp_path.iterdir())
    assert [first.name, second.name] == ['model_34997_vxlim_0.50_001', 'model_34997_vxlim_0.50_002']
    assert sorted(p.name for p in first.iterdir()) == ['audio.wav', 'metadata.json', 'velocity.npz']
    with wave.open(str(first / 'audio.wav')) as wav:
        assert wav.getframerate() == FS and wav.getnchannels() == 1 and wav.getsampwidth() == 2
        assert abs(wav.getnframes() - .2 * FS) <= 1
        assert np.all(np.frombuffer(wav.readframes(wav.getnframes()), '<i2') == 1234)
    with np.load(first / 'velocity.npz') as rows:
        np.testing.assert_equal(rows['sequence'], [5, 6, 7])
        np.testing.assert_allclose(rows['vx_limit'], [.5, .5, .55])
        np.testing.assert_allclose(rows['policy_cmd'][:, 0], .4)
        np.testing.assert_allclose(rows['requested_cmd'][:, 0], .5)
        np.testing.assert_equal(rows['measured_valid'], [True, False, False])
        np.testing.assert_allclose(rows['measured_velocity'][0], [.39, .01, .02])
        assert np.all(np.isnan(rows['measured_velocity'][1:]))
        # A sender predating raw LowState capture still records audio and commands.
        assert not rows['leg_odom_valid'].any()
        assert np.isnan(rows['leg_odom_vx']).all()
    meta = json.loads((first / 'metadata.json').read_text())
    assert meta['stop_reason'] == end_button
    assert meta['status'] == 'saved' and meta['measured_missing_count'] == 2 and meta['execute'] is False
    assert abs(meta['audio_start_monotonic'] - meta['start_monotonic']) <= 1 / FS
    assert json.loads((second / 'metadata.json').read_text())['status'] == 'partial'


def test_leg_velocity_stance_sign_rotation_and_slip():
    model = Go2Kinematics()
    rows = np.zeros(8, dtype=SCHEMA)
    rows['sequence'] = np.arange(len(rows))
    rows['ls_tick'] = rows['sequence'] * 20
    rows['policy_t'] = 10. + rows['ls_tick'] / 1000
    forward = np.array([0., 0., .5, -.4, .1, 0., 0., 0.])
    lateral = np.array([0., 0., .2, .1, -.2, 0., 0., 0.])
    body = np.column_stack((forward, lateral, np.zeros(len(rows))))
    rows['ls_gyro'] = [.12, -.2, .4]
    rows['ls_ff'] = [60, 15, 12, 50]  # FR and RL are loaded
    for i, leg in enumerate(LEGS):
        q = np.tile([-.12 + i * .05, .8, -1.6], (len(rows), 1))
        joints = slice(3*i, 3*i+3)
        rows['ls_q'][:, joints] = q
        pos, _ = model.position_jacobian(leg, q)
        # Generate joint rates using finite differences, independent of the analytic Jacobian.
        jac = np.stack([(model.position_jacobian(leg, q + delta)[0]
                         - model.position_jacobian(leg, q - delta)[0]) / 2.e-6
                        for delta in np.eye(3)*1.e-6], axis=-1)
        relative = -body - np.cross(rows['ls_gyro'], pos)
        rows['ls_dq'][:, joints] = np.linalg.solve(jac, relative[..., None])[..., 0]
    rows['ls_dq'][:, 3:9] = 5.  # swinging legs must not enter the mean
    rows['ls_dq'][5, 10] += 6.  # loaded feet disagree
    rows['ls_ff'][6, 3] = 0    # only one loaded leg
    rows['ls_ff'][7] = 0       # airborne
    result = estimate_leg_odometry(rows)
    np.testing.assert_equal(result['leg_odom_valid'], [False, True, True, True, True, False, False, False])
    np.testing.assert_allclose(result['leg_odom_vx'][1:5], forward[1:5], atol=1.e-6)
    np.testing.assert_allclose(result['leg_odom_vy'][1:5], lateral[1:5], atol=1.e-6)
    assert np.isnan(result['leg_odom_vx'][5:]).all()


def test_leg_velocity_does_not_bridge_gaps_or_duplicate_states():
    rows = np.zeros(8, dtype=SCHEMA)
    rows['policy_t'] = 10. + .02*np.arange(8)
    rows['ls_ff'] = 50.
    rows['sequence'] = [1, 2, 3, 6, 7, 8, 9, 10]
    rows['ls_tick'] = [(1 << 32) - 20, 0, 0, 40, 60, 200, 220, 240]
    rows['ls_gyro'][-1] = np.nan
    np.testing.assert_equal(estimate_leg_odometry(rows)['leg_odom_valid'],
                            [False, True, False, False, True, False, True, False])


def test_numbers_survive_restart_and_collisions(tmp_path):
    (tmp_path / 'model_3_vxlim_0.50_007').mkdir()
    with ThreadPoolExecutor(4) as pool:
        names = sorted(p.name for p in pool.map(lambda _: new_directory(tmp_path, 'model_3.pt', .5), range(3)))
    assert names == [f'model_3_vxlim_0.50_{i:03}' for i in (8, 9, 10)]
    assert new_directory(tmp_path, 'model_3.pt', .55).name == 'model_3_vxlim_0.55_001'
    assert new_directory(tmp_path, 'model_4.pt', .5).name == 'model_4_vxlim_0.50_001'


def test_wireless_launcher_records_a_take_without_hardware(tmp_path):
    """Run the real foreground launcher and recorder with synthetic PCM and loopback policy packets."""
    import os
    from pathlib import Path
    import shutil
    import subprocess

    root = Path(__file__).resolve().parents[2]
    launch = Path('scripts/wireless_control/rl_walk_wireless_remote.sh')
    for rel in [launch, Path('src/db_collector/wireless_recorder.py'), Path('src/db_collector/sync_record_rl.py'),
                Path('src/db_preprocessing/scripts/leg_odometry.py'), Path('src/db_preprocessing/scripts/go2_kinematics.py'),
                Path('src/db_preprocessing/models/go2_description.urdf')]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, tmp_path / rel)
    mic = tmp_path / 'arecord'
    mic.write_text(
        '#!/usr/bin/env python3\nimport os, time\nwhile True:\n'
        '    os.write(1, bytes.fromhex("0100") * 480)\n    time.sleep(.01)\n')
    mic.chmod(0o755)
    (tmp_path / 'scripts/run_go2_real_closed_loop.sh').write_text('exec python3 fake_policy.py "$@"\n')
    (tmp_path / 'fake_policy.py').write_text('''
import json, socket, sys, time
args = sys.argv[1:]
assert '--record' not in args and '--execute' not in args
assert args[args.index('--input-source')+1] == 'wireless'
port = int(args[args.index('--record-port')+1])
p = dict(kind='go2_policy_command', take_id=1, recording=True, transition=time.monotonic(),
         model='model_34997.pt', start_limit=.5, vx_limit=.5, measured=None,
         execute=False, condition=None, checkpoint_sha256='test', reason='START',
         requested=[.5,0,0], velocity=[.1,0,0])
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
    for seq in range(15):
        now = time.monotonic()
        p.update(sequence=seq, monotonic=now, lowstate=dict(tick=seq*10, q=[0.]*12, dq=[0.]*12,
                                                            ff=[50,50,50,50], gyro=[0.,0.,0.]))
        if seq == 12:
            p.update(recording=False, transition=now)
        sender.sendto(json.dumps(p).encode(), ('127.0.0.1', port))
        time.sleep(.01)
''')
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", GO2_MIC_HOST='', GO2_NETWORK_INTERFACE='lo')
    result = subprocess.run(['bash', str(tmp_path / launch), '--model', '34997', '--record'],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert 'REC 준비 완료' in result.stdout and 'REC 저장 완료' in result.stdout
    folder = tmp_path / 'scripts/wireless_control/data/model_34997_vxlim_0.50_001'
    meta = json.loads((folder / 'metadata.json').read_text())
    assert meta['command_count'] == meta['measured_missing_count'] == 12
    assert meta['leg_odom_valid_count'] > 0
    with np.load(folder / 'velocity.npz') as rows:
        assert rows['ls_q'].shape == rows['ls_dq'].shape == (12, 12)
        assert rows['ls_ff'].shape == (12, 4) and rows['ls_gyro'].shape == (12, 3)
        np.testing.assert_equal(rows['ls_tick'], np.arange(12)*10)
        np.testing.assert_equal(rows['leg_odom_vx'][rows['leg_odom_valid']], 0.)
    assert meta['audio_samples'] > 0 and meta['stop_reason'] == 'START'
    with wave.open(str(folder / 'audio.wav')) as wav:
        assert wav.getnframes() == meta['audio_samples']
