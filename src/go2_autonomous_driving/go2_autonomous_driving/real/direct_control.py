"""Local direct-velocity and measured-state protocols; no hardware I/O."""
import json
import math
import time
import uuid

import numpy as np

from ..core import CommandWatchdog, Velocity, command_packet
from .real_control import gravity_body, remote_estop, wireless_motion_axes

KEYBOARD_SPEED_KEYS = ('keyboard_forward_speed', 'keyboard_lateral_speed', 'keyboard_yaw_rate')
VELOCITY_LIMIT_KEYS = ('max_forward_speed', 'max_lateral_speed', 'max_yaw_rate')
# Unitree SDK button bits in wireless_remote[3] (the high byte of the button field).
BUTTON_X = 0x04
BUTTON_Y = 0x08
BUTTON_START = 0x04  # wireless_remote[2], low byte of the SDK button field
WIRELESS_SPEED_STEP = 0.05  # m/s per press


def keyboard_speed_settings(config):
    limits = [config[key] for key in VELOCITY_LIMIT_KEYS]
    speeds = [min(config[key], limit) for key, limit in zip(KEYBOARD_SPEED_KEYS, limits)]
    return dict(keyboard_speeds=speeds, velocity_limits=limits)


def velocity_packet(command, sequence, now, session, intent):
    data = json.loads(command_packet(command, sequence, now, session))
    data.update(kind='go2_direct_velocity', intent=intent)
    return json.dumps(data, allow_nan=False).encode()


class WirelessCommandGate:
    """Require a neutral sample in each enabled session and after every radio gap."""
    def __init__(self, config):
        self.deadzone = config['wireless_deadzone']
        if not 0 <= self.deadzone < 1:
            raise ValueError('wireless_deadzone must be in [0, 1)')
        self.limits = np.array([config[key] for key in VELOCITY_LIMIT_KEYS], dtype=float)
        self.max_forward_speed = float(self.limits[0])
        self.limits[0] = min(0.50, self.max_forward_speed)
        self.previous_speed_buttons = 0
        self.start_down = False
        self.record_enabled = bool(config.get('record_port'))
        self.take_id = 0
        self.recording = False
        self.record_stamp = 0.
        self.record_limit = 0.
        self.record_reason = 'idle'
        self.session = None
        self.waiting_neutral = True
        self.reason = 'waiting for ready'
        self.requested = np.zeros(3)
        self.header = 'unknown'
        self.remote_status = 'UNKNOWN'

    def is_neutral(self, remote):
        try:
            axes = wireless_motion_axes(remote)
        except (ValueError, TypeError, OverflowError):
            return False
        return not remote_estop(remote) and np.all(np.abs(axes) <= self.deadzone)

    def sample(self, remote, session, enabled, *, report=print):
        """Return a velocity or None to discard any pending velocity ramp."""
        if session != self.session:
            self.stop_recording('radio session changed')
            self.session = session
            self.waiting_neutral = True
        self.requested = np.zeros(3)
        self.header = 'unknown'
        self.remote_status = 'INVALID'
        try:
            packet = bytes(remote)
            self.header = packet[:2].hex(' ')
            if packet == bytes(40):
                self.remote_status = 'NO_SIGNAL'
            axes = wireless_motion_axes(packet)
        except (ValueError, TypeError, OverflowError) as error:
            self.stop_recording('invalid radio packet')
            self.waiting_neutral = True
            self.reason = str(error)
            return None
        self.remote_status = 'VALID'
        buttons = packet[3] & (BUTTON_X | BUTTON_Y)
        pressed = buttons & ~self.previous_speed_buttons
        self.previous_speed_buttons = buttons
        start_down = bool(packet[2] & BUTTON_START)
        start_pressed = start_down and not self.start_down
        self.start_down = start_down
        if enabled and not self.waiting_neutral and pressed and buttons in (BUTTON_X, BUTTON_Y):
            increase = buttons == BUTTON_Y
            before = self.limits[0]
            target = round(before + (WIRELESS_SPEED_STEP if increase else -WIRELESS_SPEED_STEP), 10)
            self.limits[0] = min(self.max_forward_speed, max(0., target))
            bound = ' (최대 도달)' if increase else ' (최소 도달)'
            report(f'[{"Y" if increase else "X"}] 전후진 상한 {before:.2f} → {self.limits[0]:.2f} m/s'
                   f' / 최대 {self.max_forward_speed:.2f} m/s' + (bound if self.limits[0] == before else ''))
        if start_pressed:
            if not self.record_enabled:
                report('[START] 기록 꺼짐. 기록하려면 --check-remote 없이 --record로 실행하세요.')
            elif not enabled or self.waiting_neutral:
                report('[START] 기록 대기. READY 후 스틱을 중앙에 두고 START를 뗐다가 다시 누르세요.')
            elif self.recording:
                self.stop_recording('START')
                report(f'[START] 구간 {self.take_id} 저장 요청')
            else:
                self.take_id += 1
                self.recording = True
                self.record_limit = float(self.limits[0])
                self.record_stamp = time.monotonic()
                self.record_reason = 'START'
                report(f'[START] 구간 {self.take_id} 기록 시작 요청')
        if not enabled:
            self.stop_recording('input unavailable')
            self.waiting_neutral = True
            self.reason = 'waiting for ready' if self.is_neutral(packet) else 'center sticks'
            return None
        travel = np.maximum(np.abs(axes) - self.deadzone, 0.) / (1. - self.deadzone)
        self.requested = np.sign(axes) * travel * self.limits
        if self.waiting_neutral and np.any(travel):
            self.reason = 'center sticks'
            return None
        self.waiting_neutral = False
        self.reason = 'active'
        return self.requested

    def stop_recording(self, reason):
        if self.recording:
            self.recording = False
            self.record_stamp = time.monotonic()
            self.record_reason = reason


class DirectCommandGate:
    """Latch timeout until a new key intent; never resume an expired command."""
    def __init__(self, config):
        self.config = config
        self.session = None
        self.intent = None
        self.expired_intent = None
        self.reason = 'waiting for a direction key'
        self._new_watchdog()

    def _new_watchdog(self):
        c = self.config
        self.watchdog = CommandWatchdog(c['command_timeout'], c['max_forward_speed'],
                                       c['max_lateral_speed'], c['max_yaw_rate'])

    def set_session(self, session):
        if session != self.session:
            self.session = session
            self.intent = self.expired_intent = None
            self._new_watchdog()
            self.reason = 'waiting for a direction key'

    def sample(self, now):
        if self.intent is not None and now - self.watchdog.stamp > self.config['command_timeout']:
            self.expired_intent = self.intent
            self.reason = 'keyboard timeout; press a direction key again'
        if self.intent is None or self.intent == self.expired_intent:
            return Velocity()
        return self.watchdog.sample(now)

    def receive(self, payload, now):
        self.sample(now)  # Expire before considering a late resumed sender.
        try:
            packet = json.loads(payload)
            intent = packet['intent']
            if (packet['kind'] != 'go2_direct_velocity' or packet['session'] != self.session
                    or not isinstance(intent, str) or not intent or intent == self.expired_intent):
                return False
            if not self.watchdog.receive(payload, now):
                return False
        except (ValueError, KeyError, TypeError, AttributeError):
            return False
        self.intent = intent
        self.reason = 'active' if self.watchdog.command != Velocity() else 'stopped by keyboard'
        return True


def decode_velocity_keys(buffer):
    keys = []
    while buffer:
        if buffer[0] == '\x1b':
            if len(buffer) < 3:
                break
            if buffer[1] == '[':
                key = {'A': 'w', 'B': 'x', 'C': 'd', 'D': 'a'}.get(buffer[2])
                if key:
                    keys.append(key)
                buffer = buffer[3:]
            else:
                buffer = buffer[2:]
        else:
            key, buffer = buffer[0].lower(), buffer[1:]
            if key in ('w', 'x', 'a', 'd', 's', 'q', 'e', ' ', '\x03'):
                keys.append(key)
    return keys, buffer


class MeasuredStateReceiver:
    """Validate measured joints/IMU; no extrapolation when the source is stale."""
    def __init__(self, checkpoint_sha256=None, timeout=.3):
        self.checkpoint_sha256 = checkpoint_sha256
        self.timeout = timeout
        self.packet = None

    def fresh(self, now):
        return self.packet is not None and 0 <= now - self.packet['monotonic'] <= self.timeout

    def receive(self, payload, now):
        try:
            p = json.loads(payload)
            if p['version'] != 1 or p['kind'] != 'go2_measured_state':
                return False
            if self.checkpoint_sha256 is not None and p['checkpoint_sha256'] != self.checkpoint_sha256:
                return False
            if (not isinstance(p['session'], str) or not p['session']
                    or type(p['sequence']) is not int or p['sequence'] < 0
                    or type(p['ready']) is not bool or type(p['execute']) is not bool
                    or not isinstance(p['phase'], str)):
                return False
            stamp = p['monotonic'] = float(p['monotonic'])
            if not math.isfinite(stamp) or not -.005 <= now - stamp <= self.timeout:
                return False
            if self.packet is not None:
                if stamp <= self.packet['monotonic']:
                    return False
                if p['session'] == self.packet['session'] and p['sequence'] <= self.packet['sequence']:
                    return False
            for key, size in (('q_policy', 12), ('dq_policy', 12), ('gyro', 3), ('command', 3)):
                values = np.asarray(p[key], dtype=float)
                if values.shape != (size,) or not np.isfinite(values).all():
                    return False
            gravity_body(p['quaternion_wxyz'])
            if 'keyboard_speeds' in p or 'velocity_limits' in p:
                for field in ('keyboard_speeds', 'velocity_limits'):
                    values = p[field]
                    if (not isinstance(values, list) or len(values) != 3
                            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values)):
                        return False
                if any(speed > limit for speed, limit in zip(p['keyboard_speeds'], p['velocity_limits'])):
                    return False
            self.packet = p
            return True
        except (ValueError, TypeError, KeyError, OverflowError):
            return False


class KeyboardVelocityIntent:
    """A source change/loss clears travel; only a new key can start it again."""
    def __init__(self, config, speed_overrides=()):
        self.config = config
        self.speed_overrides = set(speed_overrides)
        self.state = MeasuredStateReceiver(timeout=config['sensor_timeout'])
        self.session = None
        self.intent = uuid.uuid4().hex
        self.command = Velocity()

    def speeds(self):
        """Explicit keyboard options > controller defaults > local JSON defaults."""
        packet = self.state.packet or {}
        advertised = packet.get('keyboard_speeds')
        limits = packet.get('velocity_limits')
        result = []
        for i, (key, limit_key) in enumerate(zip(KEYBOARD_SPEED_KEYS, VELOCITY_LIMIT_KEYS)):
            value = self.config[key]
            if advertised is not None and key not in self.speed_overrides:
                value = advertised[i]
            # Terminal 2 (--speed/--lateral-speed/--yaw-rate) owns the caps once connected.
            limit = limits[i] if limits is not None else self.config[limit_key]
            result.append(min(value, limit))
        return tuple(result)

    def ready(self, now):
        return self.state.fresh(now) and self.state.packet['ready']

    def sync(self, now):
        session = self.state.packet['session'] if self.state.packet else None
        reset = session != self.session or not self.ready(now)
        if reset:
            self.command = Velocity()
            self.intent = uuid.uuid4().hex
        self.session = session

    def handle_key(self, key, now):
        self.sync(now)
        # Same layout as the simulation keyboard: Up/Down = W/X, S/Space stop, Ctrl+C quits.
        if key in (' ', 's', '\x03'):
            self.command = Velocity()
        else:
            if not self.ready(now):
                return False
            forward, lateral, yaw = self.speeds()  # already within terminal 2's caps
            directions = {'w': Velocity(forward, 0, 0),
                          'x': Velocity(-forward, 0, 0),
                          'a': Velocity(0, lateral, 0),
                          'd': Velocity(0, -lateral, 0),
                          'q': Velocity(0, 0, yaw),    # in-place counter-clockwise
                          'e': Velocity(0, 0, -yaw)}   # in-place clockwise
            if key not in directions:
                return False
            self.command = directions[key]
        self.intent = uuid.uuid4().hex
        return True
