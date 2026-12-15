import hashlib
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from go2_autonomous_driving.core import Velocity
from go2_autonomous_driving.real.real_control import SelectGesture, wireless_sticks
from go2_autonomous_driving.real.direct_control import (DirectCommandGate, KeyboardVelocityIntent, WirelessCommandGate,
                                                   MeasuredStateReceiver, decode_velocity_keys,
                                                   velocity_packet)


@pytest.fixture
def config():
    return json.loads((Path(__file__).parents[1] / 'config/real_closed_loop.json').read_text())


@pytest.fixture
def baseline_metadata():
    project = Path(__file__).resolve().parents[3]
    checkpoint = project / 'src/go2_autonomous_driving/model_pt/model_34997.pt'
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return json.loads((project / 'artifacts/go2_real/baseline' / digest / 'policy.json').read_text())


def radio_packet(lx=0., rx=0., ly=0., buttons=0, ry=0.):
    return struct.pack('<2sH5f16x', b'\x55\x51', buttons, lx, rx, ry, 0., ly)


@pytest.mark.parametrize('interruption', [bytes(40), radio_packet(buttons=8, ry=.2),
                                          radio_packet(buttons=8, ly=1), radio_packet(buttons=12),
                                          radio_packet(buttons=0x220), None])
def test_select_requires_fresh_continuous_neutral_hold(interruption):
    gesture = SelectGesture(.05, .1)
    def observe(t, pkt):
        gesture.observe(pkt, wireless_sticks(pkt) if pkt != bytes(40) else None, t)
    held = radio_packet(buttons=8)
    for t in np.arange(0, 3., .02):
        observe(t, held)
    assert gesture.confirmed_at(0.) is None  # Already held at READY.
    observe(3., radio_packet())
    for t in np.arange(3.02, 4.4, .02):
        observe(t, held)
    assert gesture.confirmed_at(0.) is None
    if interruption is not None:
        observe(4.4, interruption)
    for t in np.arange(4.6 if interruption is None else 4.42, 7., .02):
        observe(t, held)
    assert gesture.confirmed_at(0.) is None
    observe(7., radio_packet())
    for t in np.arange(7.02, 9.01, .02):
        observe(t, held)
    assert gesture.confirmed_at(0.) is None
    observe(9.04, held)
    assert gesture.confirmed_at(0.) == 9.04
    observe(9.06, radio_packet())
    gesture.check_since(9.04)
    observe(9.08, radio_packet(ry=.2))
    observe(9.10, radio_packet())
    with pytest.raises(RuntimeError, match='interrupted'):
        gesture.check_since(9.04)


def test_wireless_deadzone_limits_and_reconnection(config):
    config.update(wireless_deadzone=.125, max_forward_speed=.6)
    gate = WirelessCommandGate(config)
    full = radio_packet(-1., 1., 1.)
    assert gate.sample(full, 1, True) is None
    np.testing.assert_array_equal(gate.sample(radio_packet(.125, -.125), 1, True), 0.)
    expected = [.5, config['max_lateral_speed'], -config['max_yaw_rate']]
    for _ in range(3):
        np.testing.assert_allclose(gate.sample(full, 1, True), expected)
    np.testing.assert_allclose(gate.sample(radio_packet(ly=-.5625), 1, True), [-.25, 0., 0.])
    assert gate.sample(bytes(40), 1, True) is None
    assert gate.remote_status == 'NO_SIGNAL'
    np.testing.assert_array_equal(gate.requested, 0.)
    assert gate.sample(full, 2, True) is None
    np.testing.assert_array_equal(gate.sample(radio_packet(), 2, True), 0.)
    np.testing.assert_allclose(gate.sample(full, 2, True), expected)
    assert gate.sample(bytes(10), 2, True) is None
    assert gate.sample(full, 2, True) is None


def test_wireless_xy_speed_steps_boundaries_and_logs(config):
    config['max_forward_speed'] = .58
    gate = WirelessCommandGate(config)
    x, y = 1 << 10, 1 << 11  # SDK 16-bit button field
    messages = []
    def sample(buttons=0, **axes):
        return gate.sample(radio_packet(buttons=buttons, **axes), 1, True, report=messages.append)

    sample()
    np.testing.assert_array_equal(sample(y), [0, 0, 0])
    np.testing.assert_allclose(sample(y, ly=1., lx=-1., rx=1.), [.55, .15, -.35])
    np.testing.assert_allclose(sample(y, ly=-1.), [-.55, 0., 0.])
    assert len(messages) == 1 and '[Y]' in messages[0] and '0.50 → 0.55' in messages[0]
    sample()
    np.testing.assert_allclose(sample(y, ly=1.), [.58, 0., 0.])
    sample()
    sample(y)
    assert '최대 도달' in messages[-1]
    decreases = [.53, .48, .43, .38, .33, .28, .23, .18, .13, .08, .03, 0., 0.]
    for expected in decreases:
        sample()
        np.testing.assert_allclose(sample(x, ly=-1., lx=-1.), [-expected, .15, 0.])
    assert len(messages) == 3 + len(decreases) and '[X]' in messages[-1] and '최소 도달' in messages[-1]


def test_wireless_speed_buttons_require_new_press_after_loss_or_startup(config):
    config['max_forward_speed'] = .12
    gate = WirelessCommandGate(config)
    x, y = 1 << 10, 1 << 11
    messages = []
    def sample(buttons, session=1, enabled=True, ly=0.):
        return gate.sample(radio_packet(buttons=buttons, ly=ly), session, enabled, report=messages.append)

    assert sample(x, enabled=False) is None
    sample(x)
    np.testing.assert_allclose(sample(x, ly=1.), [.12, 0., 0.])
    sample(0)
    sample(x | y)
    sample(x)
    assert not messages
    sample(0)
    np.testing.assert_allclose(sample(x, ly=1.), [.07, 0., 0.])
    assert gate.sample(bytes(40), 2, True, report=messages.append) is None
    assert sample(y, 2, ly=1.) is None
    sample(y, 2)
    np.testing.assert_allclose(sample(y, 2, ly=1.), [.07, 0., 0.])
    sample(0, 2)
    np.testing.assert_allclose(sample(y, 2, ly=1.), [.12, 0., 0.])
    assert len(messages) == 2


def test_start_toggles_recording_only_on_fresh_ready_press(config):
    config.update(record_port=12345, max_forward_speed=1.)
    gate = WirelessCommandGate(config)
    start, y = 1 << 2, 1 << 11
    messages = []

    def sample(buttons, session=1, enabled=True):
        gate.sample(radio_packet(buttons=buttons), session, enabled, report=messages.append)

    sample(start, enabled=False)
    sample(start)
    assert not gate.recording
    assert len(messages) == 1 and '기록 대기' in messages[0]
    sample(0)
    sample(start)
    sample(start)
    assert gate.recording and gate.take_id == 1 and gate.record_limit == .5
    assert messages[-1] == '[START] 구간 1 기록 시작 요청' and len(messages) == 2
    sample(0)
    sample(start)
    assert not gate.recording
    assert messages[-1] == '[START] 구간 1 저장 요청'
    sample(y)
    sample(start)
    assert gate.recording and gate.take_id == 2 and gate.record_limit == .55
    gate.sample(bytes(40), 1, True)
    assert not gate.recording and gate.record_reason == 'invalid radio packet'
    sample(start, session=2)
    sample(start, session=2)
    assert not gate.recording
    sample(0, session=2)
    sample(start, session=2)
    sample(0, session=3)
    assert not gate.recording and gate.record_reason == 'radio session changed'
    unconfigured = WirelessCommandGate({**config, 'record_port': None})
    unconfigured.sample(radio_packet(), 1, True)
    unconfigured.sample(radio_packet(buttons=start), 1, True, report=messages.append)
    assert unconfigured.take_id == 0
    assert '기록 꺼짐' in messages[-1] and '--record' in messages[-1]


def test_record_packet_carries_policy_step_and_measured_velocity(config):
    pytest.importorskip('unitree_go')
    from unitree_go.msg import SportModeState
    from go2_autonomous_driving.real.real_robot import Robot
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend

    config.update(input_source='wireless', record_port=12345, command_mirror_ports=[], record_model='model_34997.pt')
    state = SimpleNamespace(wireless_remote=radio_packet(), tick=713, foot_force=[30, 12, 11, 40],
                            imu_state=SimpleNamespace(gyroscope=[.1, -.2, .3]))
    robot = SimpleNamespace(config=config, sport_velocity=None, wireless_losses=0, state=state,
                            select_gesture=SelectGesture(.05, .1),
                            state_time=time.monotonic(), mapping=SimpleNamespace(meta={'step_dt': .02,
                                                                                       'checkpoint_sha256': 'abc'}))
    sport = SportModeState()
    sport.stamp.sec = 2
    sport.velocity[0] = .3
    sport.yaw_speed = -.1
    Robot.on_sport_velocity(robot, sport)
    received = robot.sport_velocity
    Robot.on_sport_velocity(robot, sport)
    assert robot.sport_velocity is received
    backend = ClosedLoopBackend(robot, None, None)
    try:
        backend.phase = 'DRY READY'
        backend.command_sample(state)
        state.wireless_remote = radio_packet(ly=1., buttons=1 << 2)
        cmd = backend.command_sample(state)
        sent = []
        backend.sender.close()
        backend.sender = SimpleNamespace(sendto=lambda data, flags, addr: sent.append((json.loads(data), addr)),
                                         close=lambda: None)
        # A newer DDS frame can arrive during ONNX inference.
        robot.state = SimpleNamespace(tick=715)
        q, dq = np.arange(12, dtype=float), -np.arange(12, dtype=float)
        backend.publish_command(time.monotonic(), cmd, lowstate=(state, q, dq))
        packet, addr = sent[0]
        assert addr == ('127.0.0.1', 12345)
        assert packet['recording'] and packet['take_id'] == 1 and packet['start_limit'] == .5
        np.testing.assert_allclose(packet['requested'], [.5, 0, 0])
        np.testing.assert_allclose(packet['velocity'], [.01, 0, 0])
        np.testing.assert_allclose(packet['measured'][2], [.3, 0., -.1])
        assert packet['measured'][1] == 2_000_000_000
        assert packet['lowstate'] == dict(tick=713, q=q.tolist(), dq=dq.tolist(), ff=[30, 12, 11, 40],
                                          gyro=[.1, -.2, .3])
    finally:
        backend.close()


def test_measured_neutral_and_off_frames(config):
    gate = WirelessCommandGate(config)
    neutral = bytes.fromhex('55510000000000007a749f3a00000000000000008365c3ba0000000000000000000000000000042c')
    assert gate.is_neutral(neutral)
    np.testing.assert_array_equal(gate.sample(neutral, 1, True), 0.)
    assert gate.remote_status == 'VALID'
    assert gate.header == '55 51'
    for bad in (bytes(40), b'\x55\x50' + neutral[2:], radio_packet(ly=float('nan'))):
        assert not gate.is_neutral(bad)
        assert gate.sample(bad, 1, True) is None
        assert gate.waiting_neutral
        assert gate.sample(radio_packet(ly=1.), 1, True) is None
        np.testing.assert_array_equal(gate.sample(neutral, 1, True), 0.)


@pytest.mark.parametrize('execute', [False, True])
def test_wireless_backend_uses_checked_frame_and_resets_ramp(config, execute):
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend
    from go2_autonomous_driving.real.real_robot import Robot
    from go2_autonomous_driving.real.real_control import pack_low_state, wire_crc
    from unitree_go.msg import LowState
    config.update(input_source='wireless')
    robot = SimpleNamespace(config=config, mapping=SimpleNamespace(meta={'step_dt': .02}),
                            select_gesture=SelectGesture(.05, .1),
                            last_tick=None, state_count=0, bad_crc=0, wireless_losses=0,
                            wireless_valid=False, radio_topic_time=-float('inf'))

    def receive(packet):
        state = LowState()
        state.tick = robot.state_count + 1
        state.wireless_remote = list(packet)
        state.crc = wire_crc(pack_low_state(state))
        Robot.on_state(robot, state)
        return state

    backend = ClosedLoopBackend(robot, None, None)
    try:
        assert backend.receiver is None
        backend.execute = execute
        receive(bytes(40))
        assert backend.ready_to_arm() == (not execute)
        travel = radio_packet(ly=1.)
        receive(travel)
        assert backend.ready_to_arm() == (not execute)
        neutral = receive(radio_packet())
        assert backend.ready_to_arm()
        np.testing.assert_array_equal(backend.command_sample(neutral), 0.)
        backend.phase = backend.ready_label if execute else 'DRY READY'
        np.testing.assert_array_equal(backend.command_sample(receive(travel)), 0.)
        assert backend.wireless.waiting_neutral
        backend.command_sample(receive(radio_packet()))
        # The diagnostic topic can remain silent or resume without interrupting walking.
        for i in range(1, 4):
            if i == 2:
                Robot.on_radio(robot, None)
            np.testing.assert_allclose(backend.command_sample(receive(travel)), [.01*i, 0, 0])
        np.testing.assert_allclose(backend.command_sample(receive(radio_packet())), [.02, 0, 0])
        # Even a fresh diagnostic topic cannot mask loss in LowState.
        np.testing.assert_array_equal(backend.command_sample(receive(bytes(40))), 0.)
        assert backend.wireless.waiting_neutral
        assert 'remote=NO_SIGNAL' in backend.status()
        np.testing.assert_array_equal(backend.command_sample(receive(travel)), 0.)
        backend.command_sample(receive(radio_packet()))
        np.testing.assert_allclose(backend.command_sample(receive(travel)), [.01, 0, 0])
        # Both loss and recovery between policy samples must still latch the stop.
        receive(bytes(40))
        receive(bytes(40))
        assert robot.wireless_losses == 2
        np.testing.assert_array_equal(backend.command_sample(receive(travel)), 0.)
        assert backend.wireless.waiting_neutral
        assert 'header=[55 51]' in backend.status()
    finally:
        backend.close()


@pytest.mark.parametrize('source,execute', [('keyboard', False), ('wireless', True)])
def test_remote_check_rejects_incompatible_modes(config, tmp_path, source, execute):
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_robot import run
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='--check-remote'):
        run(SimpleNamespace(config=path, input_source=source, execute=execute, check_remote=True))


@pytest.mark.parametrize('phase', ['REMOTE CHECK', 'DRY READY', 'REAL POLICY READY'])
def test_select_in_each_mode_stops_take_and_requires_measured_standstill(config, phase, monkeypatch):
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend
    config.update(input_source='wireless', record_port=12345)
    gesture = SelectGesture(.05, .1)
    imu = SimpleNamespace(gyroscope=[0., 0., 0.])
    state = SimpleNamespace(imu_state=imu)
    robot = SimpleNamespace(config=config, sport_velocity=None, wireless_losses=0, state=state,
                            select_gesture=gesture, mapping=SimpleNamespace(meta={'step_dt': .02}))
    backend = ClosedLoopBackend(robot, None, None)
    messages = []
    backend.report_status = messages.append
    backend.phase, backend.execute = phase, phase == 'REAL POLICY READY'
    now = 0.
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    def sample(t, buttons):
        nonlocal now
        now = robot.state_time = t
        packet = state.wireless_remote = radio_packet(buttons=buttons)
        gesture.observe(packet, wireless_sticks(packet), t)
        backend.command = backend.command_sample(state)
    try:
        sample(0., 0)
        sample(.02, 4)
        assert backend.wireless.recording
        assert messages == ['[START] 구간 1 기록 시작 요청']
        messages.clear()
        sample(.04, 0)
        for i in range(3, 116):
            sample(i / 50., 8)
        assert not backend.wireless.recording and backend.wireless.record_reason == 'SELECT'
        assert len(messages) == 1
        if not backend.execute:
            assert backend.normal_requested_at is None and 'no mode change' in messages[0]
            return
        requested = backend.normal_requested_at
        assert requested is not None and 'accepted' in messages[0]
        dq = np.zeros(12)
        backend.command[0] = .001
        assert not backend.ready_for_normal(state, dq, requested + .01)
        backend.command[:] = 0
        assert not backend.ready_for_normal(state, dq, requested + .02)
        assert not backend.ready_for_normal(state, dq + .6, requested + .3)
        imu.gyroscope[2] = .4
        assert not backend.ready_for_normal(state, dq, requested + .7)
        imu.gyroscope[2] = 0.
        assert not backend.ready_for_normal(state, dq, requested + .8)
        assert backend.ready_for_normal(state, dq, requested + 1.11)
        with pytest.raises(RuntimeError, match='standstill'):
            backend.ready_for_normal(state, dq, requested + 5.1)
    finally:
        backend.close()


def frame(stamp=100., session='backend', **changes):
    data = dict(version=1, kind='go2_measured_state', monotonic=stamp, session=session, sequence=0,
                checkpoint_sha256='checkpoint', q_policy=list(range(12)), dq_policy=[0.] * 12,
                gyro=[0.] * 3, quaternion_wxyz=[1., 0, 0, 0], command=[0.] * 3,
                ready=True, execute=False, phase='DRY READY')
    data.update(changes)
    return json.dumps(data).encode()


def test_direct_timeout_requires_new_key_even_when_packets_resume(config):
    gate = DirectCommandGate(config)
    gate.set_session('backend')
    def packet(seq, stamp, intent='w', session='backend'):
        return velocity_packet(Velocity(.2, 0, 0), seq, stamp, session, intent)
    assert not gate.receive(packet(0, 100, session='old-process'), 100)
    assert gate.receive(packet(0, 100), 100)
    assert gate.sample(100.1).vx == .2
    assert gate.sample(100.4) == Velocity()
    assert not gate.receive(packet(1, 100.41), 100.41)
    assert gate.sample(100.41) == Velocity()
    assert gate.receive(packet(2, 100.42, intent='new-key'), 100.42)
    assert gate.sample(100.42).vx == .2
    gate.set_session('new-policy-session')
    assert gate.sample(100.43) == Velocity()
    assert not gate.receive(packet(3, 100.44), 100.44)


def test_replay_and_waypoint_packets_do_not_drive_direct_control(config):
    gate = DirectCommandGate(config)
    gate.set_session('backend')
    payload = velocity_packet(Velocity(.2, 0, 0), 0, 100, 'backend', 'key')
    assert gate.receive(payload, 100)
    assert not gate.receive(payload, 100.1)
    assert not gate.receive(b'{"version": 1}', 100.2)
    assert gate.sample(100.4) == Velocity()


def test_keyboard_requires_ready_and_clears_direction_after_state_loss(config):
    key = KeyboardVelocityIntent(config)
    assert not key.handle_key('w', 100)
    assert key.state.receive(frame(ready=False), 100)
    assert not key.handle_key('w', 100)
    assert key.state.receive(frame(100.01, sequence=1), 100.01)
    assert key.handle_key('w', 100.01)
    assert key.command.vx == .2
    key.sync(100.4)
    assert key.command == Velocity()
    key.state.receive(frame(100.41, sequence=2), 100.41)
    key.sync(100.41)
    assert key.command == Velocity()
    assert key.handle_key('a', 100.42)
    assert key.command.vy == .12
    key.state.receive(frame(100.43, session='rearmed'), 100.43)
    key.sync(100.43)
    assert key.command == Velocity()


def test_measured_state_rejects_stale_wrong_model_nonfinite_and_replay():
    rx = MeasuredStateReceiver('checkpoint')
    assert not rx.receive(frame(), 101)
    assert not rx.receive(frame(checkpoint_sha256='wrong'), 100)
    assert not rx.receive(frame(q_policy=[float('nan')] * 12), 100)
    assert not rx.receive(frame(quaternion_wxyz=[0.] * 4), 100)
    assert rx.receive(frame(), 100.01)
    assert not rx.receive(frame(), 100.02)
    assert not rx.fresh(100.4)


def test_arrows_and_yaw_keys_are_distinct():
    assert decode_velocity_keys('\x1b[A\x1b[D\x1b[Bxqe s') == (['w', 'a', 'x', 'x', 'q', 'e', ' ', 's'], '')
    assert decode_velocity_keys('\x1b[') == ([], '\x1b[')
    assert decode_velocity_keys('jlop') == ([], '')  # old J/L/O/P layout is gone


def test_filtered_action_feedback_and_tracking_fault_record(config, tmp_path, baseline_metadata):
    pytest.importorskip('rclpy')
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend
    from go2_autonomous_driving.real.real_control import PolicyMapping
    mapping = PolicyMapping(baseline_metadata)
    fault_path = tmp_path / 'tracking_fault.json'
    config.update(command_port=0, fault_log=str(fault_path))
    robot = SimpleNamespace(config=config, mapping=mapping)
    backend = ClosedLoopBackend(robot, None, None)
    q = mapping.to_sdk(mapping.default)
    obs = np.zeros((1, 47), dtype=np.float32)
    try:
        # A large but in-range raw target cannot jump directly to the actuators.
        previous, target = backend.policy_targets(np.full((1, 12), 3.2), obs, q, 100., True)
        np.testing.assert_allclose(target - q, .24, atol=1e-6)
        np.testing.assert_allclose(mapping.targets(previous)[1], target, atol=1e-6)
        actual_obs = mapping.observation(q, np.zeros(12), [1, 0, 0, 0], [0, 0, 0], [0, 0, 0], 1, previous)
        np.testing.assert_allclose(actual_obs[0, 35:47], .96, atol=1e-6)
        # A stuck joint must still trigger the original 0.65 rad limit.
        backend.policy_targets(np.full((1, 12), 3.2), obs, q, 100.02, False)
        _, target = backend.policy_targets(np.full((1, 12), 3.2), obs, q, 100.04, False)
        with pytest.raises(RuntimeError, match='joint=.*error=.*limit=0.650rad') as error:
            backend.check_tracking(target, q)
        backend.fault = str(error.value)
        # Invalid raw targets remain fatal, regardless of filtering.
        with pytest.raises(ValueError, match='joint limits'):
            backend.policy_targets(np.full((1, 12), 1000), obs, q, 100.06, False)
    finally:
        backend.close()
    recorded = json.loads(fault_path.read_text())
    assert recorded['tracking_failure'] is not None
    assert len(recorded['recent_policy_frames']) == 3
    assert 'requested_cmd=' in recorded['fault']


@pytest.mark.parametrize('quietpaw', [False, True])
def test_policy_reads_actual_joint_and_imu_feedback_without_navigation(config, quietpaw, baseline_metadata):
    pytest.importorskip('rclpy')
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend
    from go2_autonomous_driving.real.real_control import PolicyMapping, gravity_body
    metadata = baseline_metadata
    if quietpaw:
        from go2_autonomous_driving.real.real_quietpaw import QuietPawMapping, QUIETPAW_OBSERVATIONS
        metadata.update(policy_family='quietpaw', observation_size=48,
                        observation_names=QUIETPAW_OBSERVATIONS,
                        noise_condition=dict(min_cost_limit=.02, max_cost_limit=.35))
        mapping = QuietPawMapping(metadata, quietness=.5)
    else:
        mapping = PolicyMapping(metadata)
    config.update(command_port=0)
    q = mapping.to_sdk(mapping.default)
    dq = np.arange(12) * .01
    state = SimpleNamespace(imu_state=SimpleNamespace(quaternion=[1., 0, 0, 0], gyroscope=[.1, .2, .3]))
    robot = SimpleNamespace(config=config, mapping=mapping, state=state, state_time=time.monotonic())
    def checked_state():
        robot.state_time = time.monotonic()
        return state, q.copy(), dq.copy()
    robot.checked_state = checked_state
    observations = []
    def infer(unused, inputs):
        obs = inputs['obs'].copy()
        assert obs.shape == (1, 48 if quietpaw else 47)
        if quietpaw:
            assert obs[0, -1] == pytest.approx(.185)
        observations.append(obs)
        # An observable policy response to sensor changes, within joint limits.
        output = np.zeros((1, 12), dtype=np.float32)
        output[0, 0] = obs[0, 0] + obs[0, 11]
        return [output]
    backend = ClosedLoopBackend(robot, SimpleNamespace(run=infer), 'obs')
    worker = threading.Thread(target=backend.infer_loop)
    try:
        worker.start()
        deadline = time.monotonic() + 1
        while len(observations) < 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert len(observations) >= 3
        first = backend.target[1].copy()
        q[mapping.order[0]] += .15
        state.imu_state.gyroscope = [.4, -.2, .1]
        state.imu_state.quaternion = [np.cos(.1), np.sin(.1), 0, 0]
        count = len(observations)
        while len(observations) < count + 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert len(observations) >= count + 3
        obs = observations[-1][0]
        np.testing.assert_allclose(obs[:3], state.imu_state.gyroscope, atol=1e-6)
        np.testing.assert_allclose(obs[3:6], gravity_body(state.imu_state.quaternion), atol=1e-6)
        np.testing.assert_allclose(obs[11:23], q[mapping.order] - mapping.default, atol=1e-6)
        np.testing.assert_allclose(obs[23:35], dq[mapping.order], atol=1e-6)
        assert np.max(np.abs(backend.target[1] - first)) > .05
        assert backend.fault is None
        # Viewer failure is diagnostic only, with no loss of control feedback.
        backend.navigation_fault = 'viewer unavailable'
        assert backend.navigation_ready()
        # rclpy fixed arrays contain np.float32; telemetry must serialize these.
        state.imu_state.quaternion = np.asarray(state.imu_state.quaternion, dtype=np.float32)
        state.imu_state.gyroscope = np.asarray(state.imu_state.gyroscope, dtype=np.float32)
        sent = []
        backend.sender.close()
        backend.sender = SimpleNamespace(sendto=lambda payload, address: sent.append(payload), close=lambda: None)
        backend.telemetry()
        assert len(sent) == 2
        packet = json.loads(sent[0])
        np.testing.assert_allclose(packet['q_policy'], q[mapping.order])
        assert packet['keyboard_speeds'] == [config[k] for k in
                                            ('keyboard_forward_speed', 'keyboard_lateral_speed', 'keyboard_yaw_rate')]
        assert MeasuredStateReceiver().receive(sent[0], time.monotonic())
    finally:
        backend.stop.set()
        worker.join(timeout=2)
        backend.close()


def test_closed_loop_eases_the_trained_walking_to_standing_boundary(config, baseline_metadata):
    pytest.importorskip('rclpy')
    pytest.importorskip('unitree_go')
    from go2_autonomous_driving.real.real_closed_loop import ClosedLoopBackend
    from go2_autonomous_driving.real.real_control import PolicyMapping
    mapping = PolicyMapping(baseline_metadata)
    config = dict(config, command_port=0)
    backend = ClosedLoopBackend(SimpleNamespace(config=config, mapping=mapping), None, None)
    q = mapping.to_sdk(mapping.default)
    obs = mapping.observation(q, np.zeros(12), [1, 0, 0, 0], [0, 0, 0], [.1, 0, 0], 1, np.zeros(12))
    try:
        previous, walking = backend.policy_targets(np.full((1, 12), 3.2), obs, q, 100., True)
        standing_obs = mapping.observation(q, np.zeros(12), [1, 0, 0, 0], [0, 0, 0], [.08, 0, 0], 2, previous)
        np.testing.assert_allclose(standing_obs[0, 9:11], 0)
        previous, standing = backend.policy_targets(np.full((1, 12), -3.2), standing_obs, q, 100.02, False)
        np.testing.assert_allclose(standing - walking, -.06, atol=1e-6)
        np.testing.assert_allclose(mapping.targets(previous)[1], standing, atol=1e-6)
    finally:
        backend.close()


def test_controller_speeds_reach_keys_and_do_not_start_motion(config):
    from go2_autonomous_driving.real.direct_control import keyboard_speed_settings
    controller = dict(config, keyboard_forward_speed=.4, keyboard_lateral_speed=.1, keyboard_yaw_rate=.3)
    key = KeyboardVelocityIntent(config)
    assert key.state.receive(frame(**keyboard_speed_settings(controller)), 100)
    key.sync(100)
    assert key.command == Velocity()
    for button, expected in [('w', Velocity(.4,0,0)), ('x', Velocity(-.4,0,0)),
                             ('a', Velocity(0,.1,0)), ('d', Velocity(0,-.1,0)),
                             ('q', Velocity(0,0,.3)), ('e', Velocity(0,0,-.3)),
                             ('s', Velocity())]:
        assert key.handle_key(button, 100)
        assert key.command == expected
    assert key.handle_key(' ',100) and key.command == Velocity()
    key.handle_key('w',100)
    key.sync(101)
    assert key.command == Velocity()  # Speed handoff cannot bypass the stale-state latch.


def test_keyboard_override_beats_controller_default_but_obeys_both_limits(config):
    key = KeyboardVelocityIntent(dict(config, keyboard_forward_speed=.6),
                                 speed_overrides={'keyboard_forward_speed'})
    assert key.state.receive(frame(keyboard_speeds=[.2,.08,.2], velocity_limits=[.3,.1,.25]),100)
    assert key.speeds() == (.3,.08,.2)
    assert key.handle_key('w',100) and key.command.vx == .3
    assert key.state.receive(frame(100.01,session='new-controller',keyboard_speeds=[.1,.05,.1],
                                   velocity_limits=[.2,.1,.2]),100.01)
    key.sync(100.01)
    assert key.command == Velocity()
    assert key.handle_key('w',100.01) and key.command.vx == .2


def test_terminal2_caps_can_exceed_local_config(config):
    # --lateral-speed 0.4 on both terminals works even though the local JSON cap is lower.
    local = dict(config, max_lateral_speed=.15, keyboard_lateral_speed=.4)
    key = KeyboardVelocityIntent(local, speed_overrides={'keyboard_lateral_speed'})
    assert key.state.receive(frame(keyboard_speeds=[.2,.12,.25], velocity_limits=[.8,.4,.8]),100)
    assert key.speeds()[1] == .4
    assert key.handle_key('d',100) and key.command == Velocity(0,-.4,0)


@pytest.mark.parametrize('changes', [
    {'keyboard_speeds':[float('nan'),.1,.1], 'velocity_limits':[.8,.4,.5]},
    {'keyboard_speeds':[.9,.1,.1], 'velocity_limits':[.8,.4,.5]},
    {'keyboard_speeds':[.2,.1]},
    {'keyboard_speeds':[True,.1,.1], 'velocity_limits':[.8,.4,.5]},
    {'keyboard_speeds':[.2,.1,.1], 'velocity_limits':[.8,-.4,.5]},
])
def test_invalid_advertised_speed_is_rejected(changes):
    assert not MeasuredStateReceiver().receive(frame(**changes),100)
