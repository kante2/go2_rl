"""Host Go2 DDS backend. Default is receive/infer only; --execute arms motors."""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import socket
import signal
import struct
import sys
import threading
import time
import uuid

import numpy as np
import onnxruntime as ort
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from unitree_api.msg import Request, Response
from unitree_go.msg import LowCmd, LowState, WirelessController

from ..core import CommandWatchdog
from .real_control import (PolicyMapping, SelectGesture, gravity_body, next_period, pack_low_command,
                           pack_low_state, remote_estop, require_independent_navigation, wire_crc,
                           wireless_sticks)
from .runtime_monitor import AsyncStatusPrinter, GCPauseMonitor, MotorLoopTiming, PublishTiming


class Robot(Node):
    def __init__(self, config, mapping, *, subscribe_navigation=True):
        super().__init__('go2_learned_robot_' + uuid.uuid4().hex[:8])
        self.config, self.mapping = config, mapping
        self.state = self.odom = self.cloud = None
        self.state_time = self.odom_time = self.cloud_time = -math.inf
        self.last_tick = None
        self.bad_crc = self.state_count = 0
        self.last_other_command = -math.inf
        self.last_motor_command = None
        self.last_publish_timing = self.peak_publish_timing = None
        # Allocate before arming. Alternate buffers so a failed publish cannot
        # mutate the last successfully sent command retained for diagnostics.
        self.motor_message_index = 0
        self.policy_kp = mapping.to_sdk(mapping.meta['joint_stiffness'])
        self.policy_kd = mapping.to_sdk(mapping.meta['joint_damping'])
        self.motor_buffers = {damping: [MotorCommandBuffer(self.policy_kp, self.policy_kd, damping)
                                       for _ in range(2)] for damping in (False, True)}
        self.own_packets = deque(maxlen=128)
        self.responses = {}
        self.create_subscription(LowState, '/lowstate', self.on_state, qos_profile_sensor_data)
        self.radio_topic_time = -math.inf
        if config.get('record_port'):
            from unitree_go.msg import SportModeState
            self.sport_velocity = None
            self.create_subscription(SportModeState, '/sportmodestate', self.on_sport_velocity, qos_profile_sensor_data)
        self.wireless_losses = 0
        self.wireless_valid = False
        if config.get('input_source') == 'wireless':
            self.select_gesture = SelectGesture(config['wireless_deadzone'], config['state_timeout'])
            radio_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.create_subscription(WirelessController, '/wirelesscontroller', self.on_radio, radio_qos)
        self.create_subscription(LowCmd, '/lowcmd', self.on_command, qos_profile_sensor_data)
        if subscribe_navigation:
            self.create_subscription(Odometry, config['odom_topic'], self.on_odom, qos_profile_sensor_data)
            self.create_subscription(PointCloud2, config['cloud_topic'], self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Response, '/api/motion_switcher/response', self.on_response, 10)
        # CheckMode requests are read-only. LowCmd publisher is created only after live arming.
        self.api = self.create_publisher(Request, '/api/motion_switcher/request', 10)
        self.motor_publisher = None

    def on_state(self, msg):
        if wire_crc(pack_low_state(msg)) != msg.crc:
            self.bad_crc += 1
            return
        if self.last_tick is not None and not 0 < ((msg.tick - self.last_tick) & 0xFFFFFFFF) < 0x80000000:
            return
        self.last_tick = msg.tick
        now = time.monotonic()
        if self.config.get('input_source') == 'wireless':
            # A loss and recovery can both occur between two 50 Hz policy samples.
            try:
                sticks = wireless_sticks(msg.wireless_remote)
                self.wireless_valid = True
            except (ValueError, TypeError, OverflowError):
                sticks = None
                if self.wireless_valid:
                    self.wireless_losses += 1
                self.wireless_valid = False
            self.select_gesture.observe(msg.wireless_remote, sticks, now)
        self.state, self.state_time = msg, now
        self.state_count += 1

    def on_radio(self, msg):
        # Diagnostic only. This topic can be silent with a paired, centered remote.
        self.radio_topic_time = time.monotonic()

    def on_sport_velocity(self, msg):
        if msg.error_code:
            self.sport_velocity = None
            return
        stamp = msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec
        if stamp and self.sport_velocity and stamp == self.sport_velocity[1]:
            return
        values = [float(msg.velocity[0]), float(msg.velocity[1]), float(msg.yaw_speed)]
        yaw = float(msg.imu_state.rpy[2])
        self.sport_velocity = ((time.monotonic(), stamp, values, yaw if math.isfinite(yaw) else None)
                               if all(map(math.isfinite, values)) else None)

    def on_command(self, msg):
        # This host's rclpy does not expose the publisher GID in callbacks.
        # Compare complete wire payloads against our recent transmitted packets.
        if pack_low_command(msg) not in self.own_packets:
            self.last_other_command = time.monotonic()

    def on_odom(self, msg):
        if msg.header.frame_id.lstrip('/') == 'odom' and msg.child_frame_id.lstrip('/') == 'base_link':
            if self.odom is None or msg.header.stamp != self.odom.header.stamp:
                self.odom, self.odom_time = msg, time.monotonic()

    def on_cloud(self, msg):
        if msg.header.frame_id.lstrip('/') == 'odom':
            if self.cloud is None or msg.header.stamp != self.cloud.header.stamp:
                self.cloud, self.cloud_time = msg, time.monotonic()

    def on_response(self, msg):
        key = msg.header.identity.id
        if key in self.responses:
            self.responses[key] = msg

    def motion_api(self, api_id, parameter=None):
        request = Request()
        request.header.identity.id = time.time_ns()
        request.header.identity.api_id = api_id
        request.parameter = json.dumps(parameter or {})
        key = request.header.identity.id
        self.responses[key] = None
        try:
            self.api.publish(request)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                response = self.responses[key]
                if response is not None:
                    if response.header.status.code != 0:
                        raise RuntimeError(f'MotionSwitcher {api_id}: code {response.header.status.code}')
                    data = json.loads(response.data or '{}')
                    if api_id == 1001 and (not isinstance(data, dict) or not isinstance(data.get('name'), str)):
                        raise RuntimeError('Invalid CheckMode response; control ownership is unknown')
                    return data
                time.sleep(.01)
            raise TimeoutError(f'MotionSwitcher {api_id} timed out')
        finally:
            self.responses.pop(key, None)

    def sensor_fresh(self):
        now = time.monotonic()
        return (self.odom is not None and self.cloud is not None
                and now - min(self.odom_time, self.cloud_time) < self.config['sensor_timeout'])

    def sensor_status(self):
        now = time.monotonic()
        def age(stamp):
            return 'never' if not math.isfinite(stamp) else f'{now - stamp:.3f}s'
        return f'odom_age={age(self.odom_time)} cloud_age={age(self.cloud_time)}'

    def checked_state(self):
        state = self.state
        if state is None or time.monotonic() - self.state_time > self.config['state_timeout']:
            raise RuntimeError('LowState missing/stale')
        if remote_estop(state.wireless_remote):
            raise RuntimeError('Remote L2+B emergency stop')
        q = np.array([motor.q for motor in state.motor_state[:12]], dtype=np.float32)
        dq = np.array([motor.dq for motor in state.motor_state[:12]], dtype=np.float32)
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise RuntimeError('Non-finite motor state')
        gravity = gravity_body(state.imu_state.quaternion)
        if -gravity[2] < math.cos(math.radians(self.config['max_tilt_degrees'])):
            raise RuntimeError('Robot tilt exceeds limit')
        if max(m.temperature for m in state.motor_state[:12]) >= 75:
            raise RuntimeError('Motor temperature >= 75 C')
        return state, q, dq

    def create_motor_publisher(self):
        # Confirmed on this Go2: BEST_EFFORT, KEEP_LAST depth 1. Do not retain
        # outdated motor targets while waiting for a reliable observer's ACK.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.motor_publisher = self.create_publisher(LowCmd, '/lowcmd', qos)

    def restore_normal(self, check_request):
        if self.motor_publisher is not None:
            raise RuntimeError('SELECT return requires the RL motor publisher to be closed')
        mode = self.motion_api(1001)['name']
        check_request()
        if mode == 'normal':
            return
        if mode:
            raise RuntimeError(f'Another controller is active: {mode!r}')
        if any(p.node_name.startswith('go2_learned_robot_') and p.node_name != self.get_name()
               for p in self.get_publishers_info_by_topic('/lowcmd')):
            raise RuntimeError('Another RL motor publisher is active')
        check_request()
        try:
            self.motion_api(1002, {'name': 'normal'})
        except TimeoutError:
            print('SELECT: no SelectMode reply; checking the mode.', flush=True)
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            try:
                mode = self.motion_api(1001)['name']
            except TimeoutError:
                continue
            if mode == 'normal':
                return
            if mode:
                break
            time.sleep(.2)
        raise RuntimeError(f'Normal mode unconfirmed (last mode {mode!r}); check the mode before retrying')

    def publish_motors(self, targets, damping=False):
        timing = PublishTiming()
        buffer = self.motor_buffers[damping][self.motor_message_index]
        msg = buffer.message
        buffer.set_targets(targets)
        timing.mark('prepare')
        self.own_packets.append(buffer.seal())
        timing.mark('crc_pack')
        try:
            self.motor_publisher.publish(msg)
        finally:
            timing.mark('dds')
            self.last_publish_timing = timing.finish()
            if not damping and (self.peak_publish_timing is None
                    or self.last_publish_timing['total_ms'] > self.peak_publish_timing['total_ms']):
                self.peak_publish_timing = self.last_publish_timing
        self.last_motor_command = (time.monotonic(), msg)
        self.motor_message_index = 1 - self.motor_message_index


def make_motor_message():
    """Fixed LowCmd fields; allocation never creates a ROS motor publisher."""
    msg = LowCmd()
    msg.head = [0xFE, 0xEF]
    msg.level_flag = 0xFF
    for index, motor in enumerate(msg.motor_cmd):
        motor.mode = 1
        motor.q = 2.146e9
        motor.dq = 0.0 if index < 12 else 16000.0
        motor.kp = motor.kd = motor.tau = 0.0
    return msg


class MotorCommandBuffer:
    """Cache invariant LowCmd wire fields; update only q and CRC at 500 Hz.

    The same header/motor layout is independently exercised against
    pack_low_command in tests. Keep both ROS values and wire float32 values
    synchronized, including for targets supplied as float64.
    """
    def __init__(self, kp, kd, damping):
        self.message = make_motor_message()
        self.motors = tuple(self.message.motor_cmd[:12])
        self.damping = damping
        for motor, stiffness, damping_gain in zip(self.motors, kp, kd):
            motor.kp = 0.0 if damping else float(stiffness)
            motor.kd = 2.0 if damping else float(damping_gain)
        self.wire = bytearray(pack_low_command(self.message))
        self.q_wire = np.ndarray((12,), dtype='<f4', buffer=self.wire,
                                 offset=struct.calcsize('<4B4IH2x') + struct.calcsize('<B3x'),
                                 strides=(struct.calcsize('<B3x5f3I'),))

    def set_targets(self, targets):
        if not self.damping:
            self.q_wire[:] = targets
            for motor, target in zip(self.motors, targets):
                motor.q = float(target)

    def seal(self):
        self.message.crc = wire_crc(self.wire)
        struct.pack_into('<I', self.wire, len(self.wire) - 4, self.message.crc)
        return bytes(self.wire)


class Backend:
    ready_label = 'POLICY READY'
    ready_instruction = 'start terminal 3, then W to move; Space to stop.'
    def __init__(self, robot, session, input_name):
        self.robot, self.config, self.mapping = robot, robot.config, robot.mapping
        self.session, self.input_name = session, input_name
        self.input_source = self.config.get('input_source', 'keyboard')
        self.report_status = print
        self.receiver = None
        if self.input_source != 'wireless':
            self.receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.receiver.bind(('127.0.0.1', self.config['command_port']))
            self.receiver.setblocking(False)
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.watchdog = CommandWatchdog(self.config['command_timeout'], self.config['max_forward_speed'],
                                       self.config['max_lateral_speed'], self.config['max_yaw_rate'])
        self.session_id = uuid.uuid4().hex
        self.reset_counter = 0
        self.stop = threading.Event()
        self.fault = None
        self.target = None
        self.command = np.zeros(3)
        self.policy_steps = 0
        self.live_policy = False
        self.normal_requested_at = None
        self.execute = False
        self.output_started = False
        self.phase = 'PREFLIGHT'
        self.policy_ms = 0.0
        self.max_policy_ms = 0.0
        self.skipped_slots = 0
        self.last_skip = -math.inf
        self.telemetry_time = -math.inf
        self.telemetry_ms = 0.0
        self.max_telemetry_ms = 0.0
        self.navigation_fault = None
        self.next_telemetry = 0.0
        self.previous_position = None
        self.had_sensors = False
        self.motor_timing = deque(maxlen=100)
        self.motor_timing_failure = None

    def navigation_ready(self):
        return (self.robot.sensor_fresh() and self.navigation_fault is None
                and time.monotonic() - self.telemetry_time < self.config['sensor_timeout'])

    def ready_to_arm(self):
        return self.navigation_ready()

    def status(self):
        return (f'phase=[{self.phase}] nav={self.navigation_ready()} '
                f'{self.robot.sensor_status()} nav_fault={self.navigation_fault}')

    def policy_targets(self, output, obs, measured_q, stamp, reset):
        return self.mapping.targets(output)

    def check_tracking(self, targets, actual_q):
        limit = self.config.get('max_tracking_error', math.inf)
        error = np.abs(targets - actual_q)
        index = int(np.argmax(error))
        if error[index] > limit:
            policy_index = int(np.flatnonzero(self.mapping.order == index)[0])
            name = self.mapping.meta['joint_names'][policy_index]
            requested = getattr(self, 'requested_command', self.command)
            raise RuntimeError(
                f'Real joints deviate from commanded targets: joint={name} sdk_index={index} '
                f'error={error[index]:.3f}rad limit={limit:.3f}rad '
                f'actual={actual_q[index]:.3f} target={targets[index]:.3f} '
                f'requested_cmd={np.round(requested, 3).tolist()} '
                f'policy_cmd={np.round(self.command, 3).tolist()}; stop and inspect posture')

    def check_target(self):
        if self.fault:
            raise RuntimeError(self.fault)
        if self.stop.is_set():
            raise RuntimeError('Policy worker stopped')
        if self.target is None or time.monotonic() - self.target[0] > self.config['policy_timeout']:
            raise RuntimeError('Policy observation/output older than 100 ms')
        return self.target

    def preflight(self):
        """Exercise the warmed policy and telemetry BEFORE any controller release."""
        stable_since = None
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline:
            if self.fault or self.stop.is_set():
                raise RuntimeError(f'Preflight failed before release: {self.fault or "worker stopped"}')
            now = time.monotonic()
            valid = (self.target is not None and now - self.target[0] < 2 * self.mapping.meta['step_dt']
                     and self.ready_to_arm() and now - self.last_skip > .1)
            stable_since = (stable_since or now) if valid else None
            if stable_since is not None and now - stable_since >= 2:
                print(f'PREFLIGHT OK: policy_steps={self.policy_steps} max_infer_ms={self.max_policy_ms:.2f} '
                      f'skipped_slots={self.skipped_slots} {self.status()}; no motor output.', flush=True)
                return
            self.stop.wait(.02)
        raise RuntimeError(f'Preflight not stable; no controller release. {self.status()} '
                           f'skipped_slots={self.skipped_slots}')

    def command_sample(self, state=None):
        now = time.monotonic()
        fresh = self.navigation_ready()
        if self.had_sensors and not fresh:
            self.session_id = uuid.uuid4().hex
            self.watchdog = CommandWatchdog(self.config['command_timeout'], self.config['max_forward_speed'],
                                           self.config['max_lateral_speed'], self.config['max_yaw_rate'])
        self.had_sensors = fresh
        for _ in range(32):
            try:
                packet, _ = self.receiver.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                if json.loads(packet).get('session') != self.session_id:
                    continue
            except (ValueError, AttributeError):
                continue
            self.watchdog.receive(packet, now)
        cmd = self.watchdog.sample(now)
        enabled = fresh and (not self.execute or self.live_policy)
        return np.array([cmd.vx, cmd.vy, cmd.wz]) if enabled else np.zeros(3)

    def telemetry(self):
        now = time.monotonic()
        if now < self.next_telemetry or not self.robot.sensor_fresh():
            return
        self.next_telemetry = now + .1
        odom, cloud = self.robot.odom, self.robot.cloud
        p, q = odom.pose.pose.position, odom.pose.pose.orientation
        position = np.array([p.x, p.y, p.z])
        if self.previous_position is not None and np.linalg.norm(position - self.previous_position) > .5:
            raise RuntimeError('Odometry jumped by > 0.5 m')
        self.previous_position = position
        # Both topics already use odom: the planner's map is an alias of that
        # local frame. Do not transform the deskewed world cloud a second time.
        xyz = point_cloud2.read_points_numpy(cloud, field_names=('x', 'y', 'z'), skip_nans=True)
        xyz = np.asarray(xyz).reshape(-1, 3)
        distance = np.linalg.norm(xyz[:, :2] - position[:2], axis=1)
        xyz = xyz[(distance < self.config['scan_range']) & (distance > .35)
                  & (xyz[:, 2] > p.z - .22) & (xyz[:, 2] < p.z + .5)]
        # Voxel reduce and select nearest occupied cells if the scan is large.
        # Round coordinates also keeps UDP datagrams below 65 kB.
        if len(xyz):
            _, indices = np.unique(np.floor(xyz / .06).astype(np.int32), axis=0, return_index=True)
            xyz = xyz[indices]
            xyz = xyz[np.argsort(np.linalg.norm(xyz[:, :2] - position[:2], axis=1))[:1800]]
        v, w = odom.twist.twist.linear, odom.twist.twist.angular
        data = dict(version=1, monotonic=now, session=self.session_id, reset_counter=self.reset_counter,
                    position=position.tolist(), quaternion_wxyz=[q.w, q.x, q.y, q.z],
                    linear_velocity_body=[v.x, v.y, v.z], angular_velocity_body=[w.x, w.y, w.z],
                    points=[[round(float(value), 3) for value in row] for row in xyz])
        self.sender.sendto(json.dumps(data, separators=(',', ':'), allow_nan=False).encode(),
                           ('127.0.0.1', self.config['telemetry_port']))
        self.telemetry_time = now
        self.telemetry_ms = (time.monotonic() - now) * 1000
        self.max_telemetry_ms = max(self.max_telemetry_ms, self.telemetry_ms)

    def telemetry_loop(self):
        # Point-cloud decoding/voxel reduction never runs in the policy loop.
        while not self.stop.is_set():
            try:
                self.telemetry()
            except Exception as error:
                # Losing localization stops navigation, not the standing controller.
                self.navigation_fault = str(error)
                self.telemetry_time = -math.inf
                return
            self.stop.wait(.01)

    def publish_command(self, stamp, command, *, lowstate=None):
        """Send this policy step's velocity command to the recorder / MuJoCo mirror (config
        command_mirror_ports). Same fields as the sim command packet, so the simulation's
        CommandWatchdog accepts it. Best effort: never raises into the control loop."""
        ports = self.config.get('command_mirror_ports') or ()
        record_port = self.config.get('record_port')
        if not ports and not record_port:
            return
        try:
            packet = dict(
                version=1, kind='go2_policy_command', sequence=self.policy_steps, monotonic=stamp,
                session=self.session_id, velocity=[float(v) for v in command],
                requested=[float(v) for v in getattr(self, 'requested_command', command)],
                live=bool(self.live_policy))
            payload = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
            for port in ports:
                self.sender.sendto(payload, ('127.0.0.1', port))
            if record_port:
                packet.update(self.recording_fields())
                if packet['recording'] and lowstate is not None:
                    # The same checked LowState and SDK-order joints used by this inference.
                    state, q, dq = lowstate
                    packet['lowstate'] = dict(tick=int(state.tick), q=q.tolist(), dq=dq.tolist(),
                                              gyro=list(map(float, state.imu_state.gyroscope)),
                                              ff=list(map(int, state.foot_force)))
                record = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
                self.sender.sendto(record, socket.MSG_DONTWAIT, ('127.0.0.1', record_port))
        except (OSError, ValueError, TypeError):
            pass

    def infer_loop(self):
        previous = np.zeros(12, dtype=np.float32)
        previous_live = False
        deadline = phase_origin = time.monotonic()
        try:
            while not self.stop.is_set():
                state, q, dq = self.robot.checked_state()
                observation_time = self.robot.state_time
                started = time.monotonic()
                reset_targets = self.policy_steps == 0 or self.live_policy != previous_live
                if self.live_policy != previous_live:
                    phase_origin, previous = started, np.zeros(12, dtype=np.float32)
                    previous_live = self.live_policy
                step = round((started - phase_origin) / self.mapping.meta['step_dt'])
                command = self.command_sample(state)
                self.command = command
                obs = self.mapping.observation(q, dq, state.imu_state.quaternion,
                                               state.imu_state.gyroscope, command, step, previous)
                start = time.monotonic()
                output = self.session.run(None, {self.input_name: obs})[0]
                self.policy_ms = (time.monotonic() - start) * 1000
                self.max_policy_ms = max(self.max_policy_ms, self.policy_ms)
                previous, targets = self.policy_targets(output, obs, q, observation_time, reset_targets)
                if time.monotonic() - observation_time > self.config['policy_timeout']:
                    raise RuntimeError(f'Policy result expired before use: '
                                       f'{(time.monotonic() - observation_time) * 1000:.1f} ms')
                self.target = (observation_time, targets, previous_live)
                self.policy_steps += 1
                self.publish_command(started, command, lowstate=(state, q, dq))
                deadline, skipped = next_period(deadline, self.mapping.meta['step_dt'], time.monotonic())
                self.skipped_slots += skipped
                if skipped:
                    self.last_skip = time.monotonic()
                self.stop.wait(max(0, deadline - time.monotonic()))
        except Exception as error:
            self.fault = str(error)
            self.stop.set()

    def close(self):
        self.stop.set()
        if self.receiver is not None:
            self.receiver.close()
        self.sender.close()


def spin_until_stopped(executor, stop):
    """Stop callbacks before destroying executor guard conditions."""
    try:
        while not stop.is_set():
            executor.spin_once(timeout_sec=.05)
    except rclpy.executors.ExternalShutdownException:
        pass


def stop_executor(executor, spin, stop):
    stop.set()
    executor.wake()
    spin.join()
    executor.shutdown(timeout_sec=2)


def damp_motors(robot, reporter, check_request=None):
    reporter.submit('DAMPING for 0.5 s, then disconnecting. Support the robot.')
    error = None
    zero = np.zeros(12)
    for _ in range(100):
        if time.monotonic() - robot.last_other_command < .1:
            if check_request is not None:
                raise RuntimeError('Competing LowCmd during SELECT return')
            break
        if check_request is not None and error is None:
            try:
                check_request()
            except RuntimeError as fault:
                error = fault  # Complete emergency damping, then cancel the requested mode change.
        robot.publish_motors(zero, damping=True)
        time.sleep(.005)
    if error is not None:
        raise error


def run(args, *, backend_type=Backend, requires_navigation=True, run_policy=True,
        send_telemetry=None, mapping_factory=PolicyMapping):
    config = json.loads(args.config.read_text())
    config['input_source'] = getattr(args, 'input_source', 'keyboard')
    check_remote = getattr(args, 'check_remote', False)
    if check_remote and (args.execute or config['input_source'] != 'wireless'):
        raise ValueError('--check-remote requires wireless input and excludes --execute')
    if getattr(args, 'record_port', None) is not None:
        if check_remote or config['input_source'] != 'wireless' or not 0 < args.record_port <= 65535:
            raise ValueError('--record requires wireless policy inference (dry-run or --execute)')
        config.update(record_port=args.record_port, record_model=args.checkpoint.name)
    if getattr(args, 'fault_log', None) is not None:
        config['fault_log'] = str(args.fault_log)
    # Optional velocity caps (--speed/--lateral-speed/--yaw-rate), same meaning as the simulation.
    for option, key in (('max_speed', 'max_forward_speed'), ('max_lateral_speed', 'max_lateral_speed'),
                        ('max_yaw_rate', 'max_yaw_rate')):
        value = getattr(args, option, None)
        if value is not None:
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be positive and finite')
            config[key] = value
    if args.execute and requires_navigation:
        require_independent_navigation(config)
    metadata = json.loads((args.policy_dir / 'policy.json').read_text())
    policy_path = args.policy_dir / 'policy.onnx'
    if hashlib.sha256(policy_path.read_bytes()).hexdigest() != metadata['onnx_sha256']:
        raise RuntimeError('ONNX hash does not match policy metadata; export again')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
        raise RuntimeError('Checkpoint changed; export this checkpoint again')
    mapping = mapping_factory(metadata)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = None
    if run_policy and not check_remote:
        session = ort.InferenceSession(str(policy_path), sess_options=options, providers=['CPUExecutionProvider'])
        input_shape = [1, mapping.observation_size]
        if (len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1
                or session.get_inputs()[0].shape != input_shape
                or session.get_outputs()[0].shape != [1, 12]):
            raise RuntimeError(f'Expected {mapping.observation_size} observations and 12 actions')
        # Initialize ONNX kernels/allocations while no ROS motor publisher can exist.
        for _ in range(20):
            session.run(None, {session.get_inputs()[0].name: np.zeros(input_shape, dtype=np.float32)})
    # Keep the DDS context alive until the final damping packets are sent.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    robot = Robot(config, mapping, subscribe_navigation=requires_navigation)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(robot)
    spin_stop = threading.Event()
    spin = threading.Thread(target=spin_until_stopped, args=(executor, spin_stop), daemon=True)
    spin.start()
    backend = None
    inference = None
    telemetry = None
    motors_started = False
    released_mode = False
    return_to_normal = False
    reporter = None
    gc_monitor = GCPauseMonitor()
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and robot.state is None:
            time.sleep(.05)
        robot.checked_state()
        mode = robot.motion_api(1001)
        print(f'Connected: firmware={mode}, model={args.checkpoint.name}, '
              f'state={robot.state_count}, bad_crc={robot.bad_crc}', flush=True)
        while requires_navigation and time.monotonic() < deadline and not robot.sensor_fresh():
            time.sleep(.05)
        if requires_navigation and not robot.sensor_fresh():
            raise RuntimeError(f'Localization missing: {robot.sensor_status()}. '
                               f'Firmware mode={mode.get("name")!r}. Restore normal for default-topic dry-run; '
                               'learned walking needs independent localization.')
        backend = backend_type(robot, session, session.get_inputs()[0].name if session else None)
        backend.gc_monitor = gc_monitor
        backend.execute = args.execute
        reporter = AsyncStatusPrinter()
        backend.report_status = reporter.submit
        if check_remote:
            backend.check_remote(args.seconds)
            return
        if send_telemetry is None:
            send_telemetry = requires_navigation
        telemetry = threading.Thread(target=backend.telemetry_loop, daemon=True) if send_telemetry else None
        inference = threading.Thread(target=backend.infer_loop, daemon=True)
        if telemetry is not None:
            telemetry.start()
        inference.start()
        backend.preflight()
        if args.execute:
            backend.phase = 'WAITING ARM'
            if not sys.stdin.isatty():
                raise RuntimeError('--execute requires an interactive terminal for arming')
            print('LIVE: support the standing robot; keep remote L2+B accessible.\n'
                  'Typing ARM releases the built-in controller and moves to the learned standing pose\n'
                  f'over 3 seconds. After {backend.ready_label}: {backend.ready_instruction}\n'
                  'Ctrl+C here = damping, then disconnect.', flush=True)
            if input('Type ARM to enable motors: ').strip() != 'ARM':
                print('Not armed; no motor commands sent.')
                return
            backend.preflight()  # Recheck after an arbitrarily long operator wait.
            state, initial_q, dq = robot.checked_state()
            if not backend.ready_to_arm() or np.max(np.abs(dq)) > 1.0:
                raise RuntimeError('Arming requires fresh sensors and a stationary robot')
            if np.max(np.abs(initial_q - mapping.to_sdk(mapping.default))) > .6:
                raise RuntimeError('Arming requires a supported standing pose near the trained pose')
            backend.check_target()
            mode = robot.motion_api(1001)
            if backend.input_source == 'wireless' and not backend.ready_to_arm():
                raise RuntimeError('Wireless remote unavailable or sticks off center before release')
            if mode.get('name'):
                robot.motion_api(1003)  # ReleaseMode: live operator arming only.
                released_mode = True
            if robot.motion_api(1001).get('name'):
                raise RuntimeError('Built-in controller did not release control')
            released_at = time.monotonic()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and time.monotonic() - robot.last_other_command < .3:
                time.sleep(.01)
            if time.monotonic() - robot.last_other_command < .3:
                raise RuntimeError('Another LowCmd stream is still active; refusing motor output')
            if backend.input_source == 'wireless':
                while robot.state_time <= released_at and time.monotonic() - released_at < config['state_timeout']:
                    time.sleep(.001)
            _, initial_q, _ = robot.checked_state()
            if backend.input_source == 'wireless':
                if robot.state_time <= released_at or not backend.ready_to_arm():
                    raise RuntimeError('No fresh neutral wireless frame after release')
            robot.create_motor_publisher()
            backend.reset_counter += 1
            backend.phase = 'STANDING'
        else:
            backend.phase = 'DRY READY'
            print('DRY RUN: no LowCmd publisher; inspect outputs only.', flush=True)
        start = deadline = time.monotonic()
        next_report = start
        while not backend.stop.is_set() and (args.seconds is None or time.monotonic() - start < args.seconds):
            now = time.monotonic()
            timing = MotorLoopTiming(now, deadline)
            state, actual_q, actual_dq = robot.checked_state()
            timing.mark('state_check')
            if args.execute:
                if now - robot.last_other_command < .1:
                    motors_started = False  # Do not fight another controller, even with damping packets.
                    raise RuntimeError('Competing LowCmd stream detected')
                target = backend.check_target()
                alpha = min(1.0, (now - start) / config['stand_seconds'])
                if alpha < 1:
                    targets = initial_q + alpha * (mapping.to_sdk(mapping.default) - initial_q)
                else:
                    if not backend.live_policy and backend.ready_to_arm():
                        backend.live_policy = True
                        backend.session_id = uuid.uuid4().hex  # Clear any pre-arming waypoint.
                        backend.watchdog = CommandWatchdog(config['command_timeout'], config['max_forward_speed'],
                                                           config['max_lateral_speed'], config['max_yaw_rate'])
                        backend.phase = backend.ready_label
                        reporter.submit(f'{backend.ready_label}: {backend.ready_instruction}')
                    targets = target[1] if backend.live_policy and target[2] else mapping.to_sdk(mapping.default)
                timing.mark('target_check')
                backend.check_tracking(targets, actual_q)
                timing.mark('tracking_check')
                robot.publish_motors(targets)
                timing.mark('publish')
                motors_started = True
                backend.output_started = True
            if now >= next_report:
                peak = robot.peak_publish_timing
                publish_status = f' max_publish_ms={peak["total_ms"]:.2f}' if peak else ''
                reporter.submit(f'{"LIVE" if args.execute else "DRY"} states={robot.state_count} crc_errors={robot.bad_crc} '
                      f'inferences={backend.policy_steps} infer_ms={backend.policy_ms:.2f} '
                      f'max_infer_ms={backend.max_policy_ms:.2f} skipped={backend.skipped_slots} '
                      f'cloud_ms={backend.telemetry_ms:.2f} max_cloud_ms={backend.max_telemetry_ms:.2f} '
                      f'cmd={np.round(backend.command, 3).tolist()} {backend.status()}{publish_status}')
                next_report = now + 2
            timing.mark('status_enqueue')
            deadline += .002
            finished, frame = timing.finish(deadline)
            backend.motor_timing.append(frame)
            if deadline < finished - .01:
                if args.execute:
                    detail = robot.last_publish_timing
                    backend.motor_timing_failure = dict(frame, console_dropped=reporter.dropped,
                                                        console_error=reporter.error,
                                                        publish_detail=detail,
                                                        gc_collections=gc_monitor.snapshot())
                    raise RuntimeError(
                        f'Motor loop missed its deadline: lateness={frame["deadline_lateness_ms"]:.2f}ms '
                        f'limit=10.00ms loop={frame["loop_ms"]:.2f}ms '
                        f'wake_lateness={frame["wake_lateness_ms"]:.2f}ms '
                        f'publish={frame["publish_ms"]:.2f}ms '
                        f'prepare={detail["prepare_ms"]:.2f}ms crc={detail["crc_pack_ms"]:.2f}ms '
                        f'dds={detail["dds_ms"]:.2f}ms status_enqueue={frame["status_enqueue_ms"]:.2f}ms')
                deadline = time.monotonic()
            if (args.execute and backend.normal_requested_at is not None
                    and backend.ready_for_normal(state, actual_dq, now)):
                return_to_normal = True
                break
            time.sleep(max(0, deadline - time.monotonic()))
        if backend.fault:
            raise RuntimeError(backend.fault)
        if return_to_normal:
            backend.stop.set()
            motors_started = False  # This path owns the final damping; never send again in finally.
            damp_motors(robot, reporter, backend.check_normal_request)
            if not robot.destroy_publisher(robot.motor_publisher):
                raise RuntimeError('Failed to close RL motor publisher')
            robot.motor_publisher = None
            inference.join(timeout=2)
            if inference.is_alive():
                raise RuntimeError('Policy worker did not stop during SELECT return')
            backend.check_normal_request()
            robot.restore_normal(backend.check_normal_request)
            released_mode = False
            return_to_normal = False
            print('NORMAL RESTORED. Sport Mode confirmed; RL control ended.', flush=True)
    except Exception as error:
        if backend is not None:
            backend.fault = str(error)
        raise
    finally:
        if backend is not None:
            backend.stop.set()
        if motors_started:
            damp_motors(robot, reporter)
        if inference is not None:
            inference.join(timeout=2)
        if telemetry is not None:
            telemetry.join(timeout=2)
        if reporter is not None:
            reporter.close()
        if released_mode or return_to_normal:
            print('RL stopped. Support the robot and check the current mode with scripts/recover_go2_normal.sh.',
                  flush=True)
        if backend is not None:
            backend.close()
        stop_executor(executor, spin, spin_stop)
        robot.destroy_node()
        rclpy.try_shutdown()
        gc_monitor.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--seconds', type=float, help='Duration limit, mainly for dry-run checks')
    args = parser.parse_args()
    def interrupted(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    try:
        run(args)
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f'STOPPED: {error}', file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
