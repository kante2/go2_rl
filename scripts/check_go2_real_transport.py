#!/usr/bin/env python3
"""Exercise live arming against a fake Go2 on loopback DDS domain 94 ONLY.

No real robot transport is used. Tests ReleaseMode, CRC, 500 Hz LowCmd,
standing transition, model readiness, and damping on normal process exit.
Run via scripts/run_go2_docker.sh go2-real-python.
"""
import os

os.environ['ROS_DOMAIN_ID'] = '94'
os.environ['ROS_LOCALHOST_ONLY'] = '0'  # Explicit lo below; avoid selecting lo twice in this RMW.
os.environ['RMW_IMPLEMENTATION'] = 'rmw_cyclonedds_cpp'
os.environ['CYCLONEDDS_URI'] = '<CycloneDDS><Domain><General><Interfaces><NetworkInterface name="lo"/></Interfaces></General></Domain></CycloneDDS>'

import json
import argparse
from pathlib import Path
import pty
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np

import rclpy
from rclpy.qos import qos_profile_sensor_data
from unitree_api.msg import Request, Response
from unitree_go.msg import LowCmd, LowState

from go2_autonomous_driving.real.real_control import PolicyMapping, pack_low_command, pack_low_state, wire_crc
from go2_autonomous_driving.real.real_quietpaw import QuietPawMapping
from go2_autonomous_driving.real.direct_control import MeasuredStateReceiver, velocity_packet
from go2_autonomous_driving.core import Velocity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fault', choices=('none', 'sigint', 'estop', 'stale_state',
                                          'keyboard_timeout', 'joint_tracking', 'motor_deadline'), default='none')
    parser.add_argument('--closed-loop', action='store_true', help='Compatibility flag; closed loop is the default')
    parser.add_argument('--quietpaw', action='store_true', help='Test the shared 48-input QuietPaw/QPace controller')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--policy-dir', type=Path)
    parser.add_argument('--quietness', type=float, default=.5)
    parser.add_argument('--seconds', type=float, default=8., help='Motor-loop duration; minimum 8 seconds')
    parser.add_argument('--no-keyboard', action='store_true', help='Observe zero command without sending key intents')
    parser.add_argument('--wireless-return', action='store_true', help='Use a neutral wireless SELECT hold after READY')
    parser.add_argument('--report', type=Path, help='Save timings and any fault to a persistent JSON report')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 8:
        parser.error('--seconds must be finite and at least 8')
    if args.no_keyboard and args.fault == 'keyboard_timeout':
        parser.error('keyboard_timeout requires the fake keyboard sender')
    if args.wireless_return and args.fault not in ('none', 'estop'):
        parser.error('--wireless-return supports --fault none or estop')
    project = Path(__file__).resolve().parents[1]
    policy_dir = args.policy_dir or project / ('artifacts/go2_real_quietpaw' if args.quietpaw else 'artifacts/go2_real')
    checkpoint = args.checkpoint or project / 'src/go2_autonomous_driving/model_pt' / (
        'model_9999.pt' if args.quietpaw else 'model_10000.pt')
    metadata = json.loads((policy_dir / 'policy.json').read_text())
    mapping = QuietPawMapping(metadata, args.quietness) if args.quietpaw else PolicyMapping(metadata)
    rclpy.init()
    node = rclpy.create_node('fake_go2_transport_test')
    low = node.create_publisher(LowState, '/lowstate', qos_profile_sensor_data)
    response_pub = node.create_publisher(Response, '/api/motion_switcher/response', 10)
    firmware_pub = node.create_publisher(LowCmd, '/lowcmd', qos_profile_sensor_data)
    mode = ['normal']
    calls, motor_times, crc_errors, last_cmd, last_active = [], [], [], [], []
    fault_active = False

    def request(msg):
        calls.append(msg.header.identity.api_id)
        if msg.header.identity.api_id == 1003:
            mode[0] = ''
        if msg.header.identity.api_id == 1002:
            assert args.wireless_return and not mode[0]
            assert json.loads(msg.parameter) == {'name': 'normal'}
            assert last_cmd and all(m.kp == 0 and m.kd == 2 for m in last_cmd[0].motor_cmd[:12])
            mode[0] = 'normal'
        response = Response()
        response.header.identity = msg.header.identity
        response.data = json.dumps(dict(form='0', name=mode[0]))
        response_pub.publish(response)

    def command(msg):
        if 1002 in calls:
            assert msg.crc == 0, 'Received an RL LowCmd after SelectMode'
        if not mode[0]:
            motor_times.append(time.monotonic())
            last_cmd[:] = [msg]
            if msg.motor_cmd[0].kp > 0:
                last_active[:] = [msg]
            if wire_crc(pack_low_command(msg)) != msg.crc:
                crc_errors.append(msg.crc)

    node.create_subscription(Request, '/api/motion_switcher/request', request, 10)
    node.create_subscription(LowCmd, '/lowcmd', command, qos_profile_sensor_data)
    state = LowState()
    ready_at = None
    if args.wireless_return:
        state.wireless_remote[0], state.wireless_remote[1] = 0x55, 0x51
    state.head = [0xFE, 0xEF]
    state.imu_state.quaternion = [1., 0., 0., 0.]
    for motor, q in zip(state.motor_state, mapping.to_sdk(mapping.default)):
        motor.q = float(q)
        motor.temperature = 25
    state.bms_state.soc = 100

    def state_tick():
        if args.wireless_return and ready_at is not None and time.monotonic() - ready_at > .3:
            state.wireless_remote[2] = 0x08
        if fault_active and args.fault == 'stale_state':
            return
        if fault_active and args.fault == 'estop':
            state.wireless_remote[2], state.wireless_remote[3] = 0x20, 0x02
        if fault_active and args.fault == 'joint_tracking':
            state.motor_state[0].q = float(mapping.to_sdk(mapping.default)[0]) + .9
        state.tick += 2
        state.crc = wire_crc(pack_low_state(state))
        low.publish(state)

    def sensor_tick():
        if mode[0]:
            firmware_pub.publish(LowCmd())

    node.create_timer(.002, state_tick)
    node.create_timer(.05, sensor_tick)
    master, slave = pty.openpty()
    child = None
    log = ''
    command_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    status_socket = None
    status_receiver = MeasuredStateReceiver(mapping.meta['checkpoint_sha256'])
    measured_commands = []
    result = 'FAIL'
    with tempfile.TemporaryDirectory(prefix='go2_fake_dds_') as temporary:
        config = json.loads((project / 'src/go2_autonomous_driving/config/real_closed_loop.json').read_text())
        # Pick unused loopback UDP ports rather than a real backend's fixed ports.
        sockets = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(3)]
        for sock in sockets:
            sock.bind(('127.0.0.1', 0))
        config['command_port'], config['telemetry_port'] = [sock.getsockname()[1] for sock in sockets[:2]]
        config['keyboard_status_port'] = sockets[2].getsockname()[1]
        if args.wireless_return:
            config['telemetry_port'] = config['keyboard_status_port']
        status_socket = sockets[2]
        status_socket.setblocking(False)
        for sock in sockets[:2]:
            sock.close()
        path = Path(temporary) / 'config.json'
        path.write_text(json.dumps(config))
        sequence = 0
        def direct_tick():
            nonlocal sequence
            now = time.monotonic()
            for _ in range(64):
                try:
                    payload, _ = status_socket.recvfrom(8192)
                except BlockingIOError:
                    break
                if status_receiver.receive(payload, now):
                    measured_commands.append((now, status_receiver.packet['command']))
                    # A telemetry frame queued just before the injected jump can
                    # legitimately contain the previous measured pose.
                    if not (fault_active and args.fault == 'joint_tracking'):
                        np.testing.assert_allclose(status_receiver.packet['q_policy'],
                                                   [state.motor_state[i].q for i in mapping.order], atol=1e-6)
            if not status_receiver.fresh(now) or not status_receiver.packet['ready']:
                return
            if args.no_keyboard or args.wireless_return:
                return
            if fault_active and args.fault == 'keyboard_timeout':
                return
            command_socket.sendto(velocity_packet(Velocity(.2, 0, 0), sequence, now,
                                                status_receiver.packet['session'], 'fake-w'),
                                 ('127.0.0.1', config['command_port']))
            sequence += 1
        node.create_timer(.05, direct_tick)
        try:
            module = ('go2_autonomous_driving.real.real_quietpaw' if args.quietpaw
                      else 'go2_autonomous_driving.real.real_closed_loop')
            entry = ['-m', module]
            if args.fault == 'motor_deadline':
                # Injection exists ONLY in this domain-94 loopback test process.
                # Delay DDS once after READY, exercising the real guard/log/damping.
                entry = ['-c', '''
import importlib, time
from go2_autonomous_driving.real.real_robot import Robot
original = Robot.create_motor_publisher
def create(self):
    original(self)
    publisher = self.motor_publisher
    class DelayedPublisher:
        count = 0
        def publish(self, message):
            self.count += 1
            if self.count == 2500:
                time.sleep(.025)
            publisher.publish(message)
    self.motor_publisher = DelayedPublisher()
Robot.create_motor_publisher = create
importlib.import_module(''' + repr(module) + ''').main()
''']
            child = subprocess.Popen([
                sys.executable, *entry,
                '--checkpoint', str(checkpoint),
                '--policy-dir', str(policy_dir),
                '--config', str(path), '--execute', '--seconds', str(args.seconds),
                '--fault-log', str(Path(temporary) / 'fault.json'),
            ] + (['--input-source', 'wireless'] if args.wireless_return else [])
              + (['--quietness', str(args.quietness)] if args.quietpaw else []),
                stdin=slave, stdout=slave, stderr=slave, env=os.environ.copy())
            os.close(slave)
            armed = False
            deadline = time.monotonic() + args.seconds + 20
            while child.poll() is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.001)
                if select.select([master], [], [], 0)[0]:
                    try:
                        data = os.read(master, 65536).decode(errors='replace')
                    except OSError:
                        break
                    log += data
                    print(data, end='', flush=True)
                if not armed and 'Type ARM to enable motors:' in log:
                    os.write(master, b'ARM\n')
                    armed = True
                ready_label = '\nREAL POLICY READY:'
                if ready_at is None and ready_label in log:
                    ready_at = time.monotonic()
                if args.fault != 'none' and ready_at is not None and not fault_active and time.monotonic() - ready_at > 1:
                    if args.wireless_return and 'SELECT accepted' not in log:
                        continue
                    fault_active = True
                    if args.fault == 'sigint':
                        child.send_signal(signal.SIGINT)
            if child.poll() is None:
                child.wait(timeout=2)
            while select.select([master], [], [], 0)[0]:
                try:
                    data = os.read(master, 65536).decode(errors='replace')
                except OSError:
                    break
                if not data:
                    break
                log += data
                print(data, end='', flush=True)
            for _ in range(20):
                rclpy.spin_once(node, timeout_sec=.001)
            expected_code = 1 if args.fault in ('estop', 'stale_state', 'joint_tracking', 'motor_deadline') else 0
            assert child.returncode == expected_code, f'Backend exit: {child.returncode}, expected {expected_code}'
            if args.fault != 'none':
                assert fault_active, 'Backend stopped before the requested fault was injected'
            expected_fault = {
                'estop': ('Remote L2+B emergency stop', 'SELECT return interrupted'),
                'stale_state': ('LowState missing/stale',),
                'joint_tracking': ('Real joints deviate from commanded targets: joint=',),
                'motor_deadline': ('Motor loop missed its deadline: lateness=',),
            }.get(args.fault)
            if expected_fault:
                assert any(reason in log for reason in expected_fault), f'Wrong stop reason for {args.fault}'
            assert calls.count(1003) == 1, calls
            if args.wireless_return and args.fault == 'none':
                assert calls.count(1002) == 1 and calls[-2:] == [1002, 1001], calls
                assert 'NORMAL RESTORED.' in log
            else:
                assert 1002 not in calls and 'NORMAL RESTORED.' not in log
            assert ready_label in log and 'DAMPING' in log
            if args.quietpaw:
                assert f'{mapping.family.upper()}: 48 inputs, {mapping.description}' in log
            assert len(motor_times) > (args.seconds * 400 if args.fault == 'none' and not args.wireless_return
                                       else 1500), len(motor_times)
            assert not crc_errors
            assert all(m.kp == 0 and m.kd == 2 for m in last_cmd[0].motor_cmd[:12])
            if args.no_keyboard or args.wireless_return:
                assert measured_commands and all(max(abs(v) for v in c) == 0 for _, c in measured_commands)
            else:
                assert any(c[0] > .1 for _, c in measured_commands), 'Direct keyboard command never reached policy'
            if args.fault == 'keyboard_timeout':
                # Source is never resumed; final commands must be zero while standing remains live.
                assert all(max(abs(v) for v in c) == 0 for _, c in measured_commands[-15:])
            if args.fault == 'joint_tracking':
                fault_data = json.loads((Path(temporary) / 'fault.json').read_text())
                assert fault_data['tracking_failure'] is not None
                assert fault_data['recent_policy_frames']
                assert 'limit=0.650rad' in fault_data['fault']
            if args.fault == 'motor_deadline':
                fault_data = json.loads((Path(temporary) / 'fault.json').read_text())
                timing = fault_data['motor_timing_failure']
                assert timing['publish_detail']['dds_ms'] >= 25
                assert timing['deadline_lateness_ms'] > 10
                assert fault_data['recent_motor_timing']
                assert 'limit=10.00ms' in fault_data['fault']
            result = 'PASS'
            print(json.dumps(dict(result='PASS', fault=args.fault, domain=94, interface='lo',
                                  motor_packets=len(motor_times), crc_errors=len(crc_errors),
                                  motion_api_calls=calls), indent=2))
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
            if args.report:
                fault_path = Path(temporary) / 'fault.json'
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(dict(
                    result=result, fault=args.fault, domain=94, interface='lo', seconds=args.seconds,
                    quietpaw=args.quietpaw, quietness=args.quietness if args.quietpaw else None,
                    no_keyboard=args.no_keyboard, motor_packets=len(motor_times), crc_errors=len(crc_errors),
                    peak_publish_timing=(status_receiver.packet or {}).get('peak_publish_timing'),
                    fault_record=json.loads(fault_path.read_text()) if fault_path.exists() else None,
                ), indent=2) + '\n')
            os.close(master)
            command_socket.close()
            if status_socket is not None:
                status_socket.close()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
