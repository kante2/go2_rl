#!/usr/bin/env python3
"""실로봇 + 마이크 + 시뮬을 Enter 한 번으로 함께 녹화하는 상주 세션.

실로봇 제어(R2) 실행 중에 ROS 2 노드를 새로 띄우면, DDS 연결 과정에서 R2의 모터 루프가
10 ms 이상 멈추고 안전 정지된다. 이 프로그램은 R2보다 먼저 한 번만 실행해 DDS 연결을 유지하고,
녹화는 같은 프로세스 안에서 반복한다 (녹화를 시작·종료해도 새 DDS 참가자가 생기지 않는다).

  Enter  : 녹화 시작 (--duration 초 후 자동 저장; 녹화 중 Enter = 바로 저장)
  q      : 종료 (녹화 중이면 저장 후 종료)

저장: <dir>/<base>_v<N>_<YYYYmmdd_HHMMSS>.npz/.wav  (실로봇, sync_record_rl.py와 같은 형식)
      <dir>/<base>_v<N>_<YYYYmmdd_HHMMSS>_sim.npz   (시뮬, record_sim.py와 같은 형식)
N은 <dir>의 같은 <base> 파일을 보고 자동으로 매긴다. 시각은 모두 PC time.monotonic 수신 시각.

실로봇 npz에는 R2가 정책 스텝마다 보내는 명령(UDP --command-port 9904)도 cmd_*로 저장한다
(cmd_t, cmd_vel = 정책에 들어간 [vx, vy, wz]). 시뮬은 terminal2_simulation.sh --real-command-port 9905로
같은 명령을 직접 받는다. 정렬에는 두 파일 모두 ls_t_sync(로봇 tick / sim_time 기준, 지터 없음)를 쓴다.

마이크 dB UI(sh_folder/mic_db_ui.sh)에는 실로봇(/lowstate 발 접촉력·IMU, R2 명령)과 시뮬 상태를
UDP --ui-port 9921로 최대 50 Hz씩 넘긴다 (녹화 여부와 무관, 실패해도 무시, 0이면 끔). UI가 DDS에 붙지 않게 하려는 것이다.
녹화하지 않는 동안에도 마이크를 <dir>/.live_monitor_xxxx/audio.raw에 계속 받아 UI가 실시간 dB를 보여준다
(마이크는 한 프로그램만 열 수 있어 Enter 때 이 모니터를 멈추고 녹화가 마이크를 넘겨받는다, 5분마다 새 파일, 저장 안 함;
--no-live-mic이면 끔).

시뮬 수신·저장은 별도 프로세스(sim_worker)에서 한다. 같은 프로세스의 스레드로 받으면 ROS 콜백
(초당 ~1700개)과 GIL을 나눠 200 Hz를 못 따라가고 (2026-11-26 확인: 0.57배), 시뮬 파일이 잘린다.
"""
import argparse
from collections import deque
from datetime import datetime
import json
import multiprocessing
from pathlib import Path
import re
import select
import shutil
import signal
import socket
import sys
import tempfile
import termios
import threading
import time
import tty

from sync_record_rl import COMMAND_SCHEMA, FS, SCHEMAS, DiskStream, RemoteAudio, save_recording
from record_sim import PROJECT_ROOT, SimRecorder


UI_RATE_HZ = 50.0  # 마이크 dB UI(src/db_collector/live_db)로 보내는 상태 전달 주기


class UiForward:
    """마이크 dB UI에 실로봇/시뮬 상태를 UDP로 넘긴다 (127.0.0.1, 최대 50 Hz, 실패해도 무시).

    UI는 ROS/DDS에 붙지 않는다: R2 실행 중 새 DDS 참가자가 생기면 R2가 안전 정지되기 때문에,
    이미 DDS에 연결된 이 세션이 받은 값을 대신 넘긴다. 녹화 여부와 관계없이 항상 보낸다.
    """

    def __init__(self, port):
        self.address = ('127.0.0.1', port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if port else None
        if self.socket:
            self.socket.setblocking(False)
        self.next_send = 0.0

    def due(self, now):
        if self.socket is None or now < self.next_send:
            return False
        self.next_send = now + 1.0 / UI_RATE_HZ
        return True

    def send(self, packet):
        try:
            self.socket.sendto(json.dumps(packet, separators=(',', ':'), allow_nan=False).encode(), self.address)
        except (OSError, ValueError, TypeError):
            pass


def sim_worker(port, conn, total, rows, gaps, ui_port=0):
    """자식 프로세스: 시뮬 UDP(200 Hz)를 받아 녹화 구간을 SimRecorder로 저장한다.

    부모 → ('start', path, started) / ('stop', finished, events) / ('quit',)
    자식 → ('ready',) / ('saved', n, gaps) / ('error', message)
    ui_port가 있으면 최대 50 Hz로 발 접촉력·자세·속도·명령을 마이크 dB UI에 넘긴다.
    """
    ui = UiForward(ui_port)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C는 부모가 받아 stop을 보낸다
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        receiver.bind(('127.0.0.1', port))
    except OSError as error:
        conn.send(('error', str(error)))
        return
    receiver.settimeout(.02)
    conn.send(('ready',))
    recent = deque(maxlen=100)  # start 메시지가 오기 직전(최대 0.5초)에 받은 패킷
    recorder, last = None, None

    def add(received, payload):
        nonlocal last
        try:
            packet = json.loads(payload)
            recorder.add(received, packet)
            key = (packet['session'], packet['tick'])
        except (ValueError, KeyError, TypeError) as error:
            print('!! 잘못된 시뮬 패킷: %s' % error, flush=True)
            return
        if last and key[0] == last[0] and key[1] != last[1] + 1:
            gaps.value += 1
        last = key
        rows.value = len(recorder.rows)

    try:
        while True:
            while conn.poll():
                message = conn.recv()
                if message[0] == 'start':
                    _, path, started = message
                    recorder, last = SimRecorder(Path(path)), None
                    rows.value = gaps.value = 0
                    for received, payload in recent:
                        if received >= started:
                            add(received, payload)
                    recent.clear()
                elif message[0] == 'stop':
                    _, finished, events = message
                    recorder.rows = [row for row in recorder.rows if row[0] <= finished]
                    recorder.events = events
                    try:
                        conn.send(('saved', recorder.save(), gaps.value))
                    except Exception as error:  # noqa: BLE001
                        conn.send(('error', '%s: %s' % (type(error).__name__, error)))
                    recorder = None
                elif message[0] == 'quit':
                    return
            try:
                payload, _ = receiver.recvfrom(65536)
            except socket.timeout:
                continue
            received = time.monotonic()  # 부모와 같은 시스템 monotonic 시계
            total.value += 1
            if ui.due(received):
                try:
                    packet = json.loads(payload)
                    low, raw = packet['low'], packet['raw']
                    ui.send(dict(kind='sim_state', t=received, session=packet['session'],
                                 sim_time=packet['sim_time'], ff=low[0:4], quat=low[4:8], gyro=low[8:11],
                                 vel_w=raw['base_lin_vel_w'], command=raw['command']))
                except (ValueError, KeyError, TypeError):
                    pass
            if recorder is None:
                recent.append((received, payload))
            else:
                add(received, payload)
    except (EOFError, OSError):  # 부모 종료
        return
    finally:
        receiver.close()


LIVE_PREFIX = '.live_monitor_'   # live_db/server.py FollowSource와 같은 이름
LIVE_ROTATE_S = 300.0            # 모니터 파일을 이 주기로 새로 만든다 (48 kHz S16 ≈ 5.8 MB/분)
LIVE_RETRY_S = 2.0


class LiveMonitor:
    """녹화하지 않을 때 마이크를 임시 파일로 계속 받아 마이크 dB UI가 실시간 값을 보이게 한다 (저장 안 함)."""

    def __init__(self, directory, host, device):
        self.directory, self.host, self.device = directory, host, device
        self.audio = self.folder = None
        self.started = self.next_try = 0.0
        self.warned = False
        for old in directory.glob(LIVE_PREFIX + '*'):  # 이전 세션이 남긴 것
            shutil.rmtree(old, ignore_errors=True)

    def tick(self, now):
        """대기 중 메인 루프에서 주기적으로 호출: 꺼졌으면 다시 켜고, 오래되면 새 파일로 바꾼다."""
        audio = self.audio
        if audio is not None:
            dead = audio.proc.poll() is not None or not audio.thread.is_alive()
            if dead and not self.warned:
                self.warned = True
                print('!! 실시간 마이크 모니터 끊김 (재시도): %s' % (audio.error or 'arecord 종료'), flush=True)
            if not dead and now - self.started < LIVE_ROTATE_S:
                return
            self.stop()
        if now < self.next_try:
            return
        self.next_try = now + LIVE_RETRY_S
        try:
            self.folder = Path(tempfile.mkdtemp(prefix=LIVE_PREFIX, dir=self.directory))
            self.audio = RemoteAudio(self.host, self.device, self.folder)
            self.audio.start()
            self.started = now
        except Exception as error:  # noqa: BLE001
            print('!! 실시간 마이크 모니터 시작 실패: %s' % error, flush=True)
            self.stop()

    def stop(self):
        """녹화 시작 전(마이크 넘겨주기)과 종료 때 호출. 마이크가 풀릴 때까지 기다린다."""
        audio, folder = self.audio, self.folder
        self.audio = self.folder = None
        if audio is not None:
            if audio.samples:
                self.warned = False
            try:
                audio.stop()
            except Exception as error:  # noqa: BLE001
                print('!! 실시간 마이크 모니터 종료 오류: %s' % error, flush=True)
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)


class SimLink:
    """부모 쪽 sim_worker 핸들."""

    def __init__(self, port, ui_port=0):
        context = multiprocessing.get_context('spawn')  # ROS/스레드 시작 전에 깨끗한 프로세스로
        self.conn, child = context.Pipe()
        self.total, self.rows, self.gaps = (context.Value('q', 0, lock=False) for _ in range(3))
        self.process = context.Process(target=sim_worker,
                                       args=(port, child, self.total, self.rows, self.gaps, ui_port),
                                       daemon=True, name='record_session_sim')
        self.process.start()
        child.close()
        if not self.conn.poll(20):
            self.close()
            raise RuntimeError('시뮬 수신 프로세스가 응답하지 않습니다')
        reply = self.conn.recv()
        if reply[0] != 'ready':
            self.close()
            raise RuntimeError(reply[1])

    def start(self, path, started):
        self.conn.send(('start', str(path), started))

    def stop(self, finished, events):
        self.conn.send(('stop', finished, [(float(t), str(label)) for t, label in events]))
        if not self.conn.poll(120):
            raise RuntimeError('시뮬 저장 응답 없음')
        reply = self.conn.recv()
        if reply[0] != 'saved':
            raise RuntimeError(reply[1])
        return reply[1], reply[2]

    def close(self):
        try:
            self.conn.send(('quit',))
        except OSError:
            pass
        self.process.join(timeout=3)
        if self.process.is_alive():
            self.process.terminate()


def next_version(directory, base):
    pattern = re.compile(re.escape(base) + r'_v(\d+)_')
    found = [int(m.group(1)) for p in directory.iterdir()
             if not p.name.startswith('.') and (m := pattern.match(p.name))]
    return max(found, default=0) + 1


class Take:
    """녹화 한 번. 콜백 스레드(ROS, 시뮬 UDP)는 add()로만 쓴다."""

    def __init__(self, directory, base, args, device, sim):
        self.name = '%s_v%d' % (base, next_version(directory, base))
        self.prefix = directory / (self.name + '_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
        for suffix in ('.npz', '.wav', '_sim.npz'):
            if Path(str(self.prefix) + suffix).exists():
                raise RuntimeError('기존 파일이 있습니다: %s%s' % (self.prefix, suffix))
        self.tmp = Path(tempfile.mkdtemp(prefix='.' + self.prefix.name + '_', dir=directory))
        self.streams = {k: DiskStream(self.tmp, k, d) for k, d in SCHEMAS.items() if k != 'audio_clock'}
        if args.command_port:
            self.streams['cmd'] = DiskStream(self.tmp, 'cmd', COMMAND_SCHEMA)
        self.audio = RemoteAudio(args.host, device, self.tmp)
        self.sim, self.sim_path = sim, Path(str(self.prefix) + '_sim.npz')
        self.args, self.device = args, device
        self.lock = threading.Lock()
        self.closed = False
        self.started = time.monotonic()
        self.audio_ok = None
        self.audio_retries = 0
        self.events = [(self.started, 'move_start')]
        if self.sim:
            self.sim.start(self.sim_path, self.started)
        self.audio.start()

    def audio_dead(self):
        return bool(self.audio.error) or not self.audio.thread.is_alive() or self.audio.proc.poll() is not None

    def retry_audio(self):
        """마이크를 아직 못 열었을 때 (실시간 모니터가 막 놓은 직후 'Device or resource busy') 다시 연다."""
        try:
            self.audio.stop()
        except Exception:  # noqa: BLE001
            pass
        error = self.audio.error.strip().splitlines()
        self.audio_retries += 1
        print('  마이크 다시 여는 중 (%d): %s' % (self.audio_retries, error[-1] if error else 'arecord 종료'), flush=True)
        time.sleep(0.3)
        self.audio = RemoteAudio(self.args.host, self.device, self.tmp)
        self.audio.start()

    def add(self, stream, row):
        with self.lock:
            if not self.closed:
                self.streams[stream].append(row)

    def status(self, now):
        return '%.0f초 | lowstate=%d sport=%d lowcmd=%d%s | audio=%.1f초%s' % (
            now - self.started, self.streams['ls'].count, self.streams['sp'].count,
            self.streams['lc'].count,
            ' R2명령=%d' % self.streams['cmd'].count if 'cmd' in self.streams else '', self.audio.samples / FS,
            ' | sim=%d 끊김 %d' % (self.sim.rows.value, self.sim.gaps.value) if self.sim else '')

    def finish(self, reason):
        with self.lock:
            self.closed = True
        finished = time.monotonic()
        self.events += [(finished, 'move_stop'), (finished, 'end')]
        print('종료 사유: %s. 저장 중...' % reason, flush=True)
        try:
            self.audio.stop()
        finally:
            for stream in self.streams.values():
                stream.close()
        a = self.args
        meta = dict(controller='rl', passive=True, vx=float('nan'), vy=float('nan'), vyaw=float('nan'),
                    duration=finished - self.started, pre=0., jump_wait=0., settle=0., post=0.,
                    start_jump=False, end_jump=False, jump_id=-1, move=False,
                    event_semantics='move_start/stop delimit recording, not robot commands',
                    command_velocity_recorded=bool(self.streams.get('cmd') and self.streams['cmd'].count),
                    command_source='R2 per-step policy command (cmd_*), UDP %s' % a.command_port,
                    stop_reason=reason,
                    host=a.host or 'local', device=self.device,
                    topics=dict(low=a.low, sport=a.sport, lowcmd=a.lowcmd),
                    counts={k: s.count for k, s in self.streams.items()},
                    audio_error=self.audio.error, timestamp_clock='PC time.monotonic receive time',
                    recorder='record_session', sim_file=str(self.sim_path) if self.sim else None)
        try:
            save_recording(self.prefix, self.streams, self.audio, self.events, meta)
        except Exception:
            print('!! 실로봇 저장 실패. 복구용 원시 기록 보존: %s\n'
                  '   복구: python3 src/db_collector/sync_record_rl.py --recover %s' % (self.tmp, self.tmp),
                  file=sys.stderr, flush=True)
        else:
            shutil.rmtree(self.tmp)
        if self.sim:
            try:
                n, gaps = self.sim.stop(finished, self.events)  # same recording events in both files
            except Exception as error:  # noqa: BLE001
                n = -1
                print('!! 시뮬 저장 실패: %s' % error, file=sys.stderr, flush=True)
            else:
                print('저장: %s (물리 스텝 %d, 끊김 %d)' % (self.sim_path, n, gaps), flush=True)
            if 'cmd' in self.streams and not self.streams['cmd'].count:
                print('!! R2 명령 수신 없음: real_closed_loop.json command_mirror_ports에 %d이 있는지, '
                      'R2를 새 코드로 다시 켰는지 확인' % a.command_port, flush=True)
            if not n:
                print('!! 시뮬 수신 없음: terminal2_simulation.sh를 --state-port %d로 실행했는지 확인'
                      % a.sim_port, flush=True)
        if not self.audio.samples or not self.streams['ls'].count or reason.startswith('error'):
            print('!! 불완전한 기록입니다 (오디오/lowstate 확인).%s' % (
                ' 오디오 오류: ' + self.audio.error.strip().splitlines()[-1] if self.audio.error.strip() else ''),
                file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True, help='파일 이름 앞부분, 예: NORMAL_0.5_0.5 (뒤에 _v<N>_<시각>)')
    parser.add_argument('--dir', type=Path, default=Path('src/sim_to_real_data/real_sim'),
                        help='저장 폴더, 프로젝트 루트 기준')
    parser.add_argument('--duration', type=float, help='녹화 시간 [초], 오디오 수신 시작부터 (생략하면 Enter까지)')
    parser.add_argument('--sim-port', type=int, default=9881, help='시뮬 --state-port (0이면 시뮬 녹화 안 함)')
    parser.add_argument('--command-port', type=int, default=9904,
                        help='R2 정책 명령 UDP (real_closed_loop.json command_mirror_ports; 0이면 저장 안 함)')
    parser.add_argument('--host', help='원격 마이크 SSH 주소 (예: unitree@192.168.123.18). 생략하면 이 PC 마이크')
    parser.add_argument('--card', help='ALSA 카드 이름 (원격 기본 Microphone)')
    parser.add_argument('--device', help='ALSA 장치 전체 이름')
    parser.add_argument('--ui-port', type=int, default=9921,
                        help='마이크 dB UI(sh_folder/mic_db_ui.sh)에 실로봇/시뮬 상태를 넘길 UDP 포트 (0이면 안 보냄)')
    parser.add_argument('--no-live-mic', action='store_true',
                        help='녹화하지 않을 때 마이크를 열어 두지 않음 (UI 실시간 dB는 녹화 중에만 나옴)')
    parser.add_argument('--low', default='/lowstate')
    parser.add_argument('--sport', default='/sportmodestate')
    parser.add_argument('--lowcmd', default='/lowcmd')
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error('Enter/q 입력을 받을 터미널에서 실행하세요.')
    base = re.sub(r'[^\w.-]+', '_', args.base).strip('._') or 'record'
    directory = args.dir if args.dir.is_absolute() else PROJECT_ROOT / args.dir
    directory.mkdir(parents=True, exist_ok=True)
    device = args.device or ('plughw:CARD=%s,DEV=0' % (args.card or 'Microphone')
                             if args.card or args.host else 'default')
    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from rclpy.signals import SignalHandlerOptions
        from unitree_go.msg import LowState, SportModeState, LowCmd
    except ImportError as exc:
        parser.error('ROS 2 / unitree_ros2 환경을 source하세요: ' + str(exc))

    state = dict(take=None, command=None)  # command: R2가 마지막으로 보낸 정책 명령 (UI 전달용)
    counts = dict(ls=0, sp=0, lc=0, sim=0, cmd=0)
    quit_event = threading.Event()
    ui = UiForward(args.ui_port)

    class Listener(Node):
        def __init__(self):
            super().__init__('record_session')
            qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
            self.create_subscription(LowState, args.low, self.low, qos)
            self.create_subscription(SportModeState, args.sport, self.sport, qos)
            self.create_subscription(LowCmd, args.lowcmd, self.command, qos)

        def low(self, msg):
            counts['ls'] += 1
            now = time.monotonic()
            if ui.due(now):
                imu, command = msg.imu_state, state['command']
                ui.send(dict(kind='real_state', t=now, tick=msg.tick, ff=[int(v) for v in msg.foot_force],
                             gyro=[float(v) for v in imu.gyroscope], rpy=[float(v) for v in imu.rpy],
                             command=command and command[1], command_age=command and now - command[0],
                             live=command and command[2]))
            take = state['take']
            if take is None:
                return
            motors, imu = msg.motor_state[:12], msg.imu_state
            take.add('ls', (time.monotonic(), msg.tick, msg.foot_force,
                            imu.accelerometer, imu.gyroscope, imu.rpy, imu.quaternion,
                            [m.q for m in motors], [m.dq for m in motors], [m.tau_est for m in motors],
                            [m.ddq for m in motors]))

        def sport(self, msg):
            counts['sp'] += 1
            take = state['take']
            if take is not None:
                take.add('sp', (time.monotonic(), msg.mode, msg.gait_type, msg.foot_raise_height,
                                msg.body_height, msg.velocity, msg.yaw_speed, msg.position, msg.foot_force,
                                msg.foot_position_body, msg.foot_speed_body))

        def command(self, msg):
            counts['lc'] += 1
            take = state['take']
            if take is not None:
                motors = msg.motor_cmd[:12]
                take.add('lc', (time.monotonic(), *[[getattr(m, k) for m in motors]
                                                    for k in ('kp', 'kd', 'q', 'dq', 'tau')]))

    def command_loop(receiver):
        while not quit_event.is_set():
            try:
                payload, _ = receiver.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            received = time.monotonic()
            counts['cmd'] += 1
            take = state['take']
            if take is None and not ui.socket:
                continue
            try:
                p = json.loads(payload)
                state['command'] = (received, [float(v) for v in p['velocity']], bool(p.get('live', True)))
                if take is None:
                    continue
                take.add('cmd', (float(p['monotonic']), received, int(p['sequence']), p['velocity'],
                                 p.get('requested', p['velocity']), bool(p.get('live', True))))
            except (ValueError, KeyError, TypeError) as error:
                print('!! 잘못된 R2 명령 패킷: %s' % error, flush=True)

    def spin_loop(executor):
        while not quit_event.is_set() and rclpy.ok():
            executor.spin_once(timeout_sec=0.1)

    def on_signal(number, frame):
        quit_event.set()

    command_receiver = None
    if args.command_port:
        command_receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            command_receiver.bind(('127.0.0.1', args.command_port))
        except OSError:
            parser.error('UDP %d 사용 중: 다른 record_session이 켜져 있는지 확인하세요.' % args.command_port)
        command_receiver.settimeout(.1)
    sim = None
    if args.sim_port:
        try:
            sim = SimLink(args.sim_port, args.ui_port)  # rclpy.init 전에 시작
        except RuntimeError as error:
            parser.error('시뮬 UDP %d 수신 불가 (%s): 기존 sim_record.sh(S3)를 끄세요. '
                         '이 세션이 시뮬도 녹화합니다.' % (args.sim_port, error))

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Listener()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threads = [threading.Thread(target=spin_loop, args=(executor,), daemon=True)]
    if command_receiver:
        threads.append(threading.Thread(target=command_loop, args=(command_receiver,), daemon=True))
    for thread in threads:
        thread.start()
    handlers = {sig: signal.signal(sig, on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
    terminal = termios.tcgetattr(sys.stdin.fileno())
    live = None if args.no_live_mic else LiveMonitor(directory, args.host, device)

    def prompt():
        print('\n대기 중 | 다음: %s_v%d | Enter: 녹화 시작%s | q: 종료' % (
            base, next_version(directory, base),
            ' (%g초)' % args.duration if args.duration else ''), flush=True)

    print('녹화 세션: %s → %s | 마이크 %s %s | 시뮬 UDP %s' % (
        base, directory, args.host or 'local', device, args.sim_port or '없음'), flush=True)
    print('※ 실로봇 제어(R2)보다 먼저 켜 두고, 끝날 때까지 이 세션을 유지하세요.', flush=True)
    try:
        tty.setcbreak(sys.stdin.fileno())
        before, mark = dict(counts, sim=sim.total.value if sim else 0), time.monotonic()
        time.sleep(2)
        counts['sim'] = sim.total.value if sim else 0
        rates = {k: (counts[k] - before[k]) / (time.monotonic() - mark) for k in counts}
        print('수신 확인: lowstate %.0fHz | sport %.0fHz | lowcmd %.0fHz | sim %.0fHz | R2명령 %.0fHz' % (
            rates['ls'], rates['sp'], rates['lc'], rates['sim'], rates['cmd']), flush=True)
        if not rates['ls']:
            print('!! lowstate 수신 없음 (로봇 연결 / ROS_DOMAIN_ID 확인)', flush=True)
        prompt()
        next_status = 0.
        while not quit_event.is_set():
            key = b''
            if select.select([sys.stdin], [], [], 0.1)[0]:
                key = sys.stdin.buffer.raw.read(1)
            take = state['take']
            now = time.monotonic()
            if take is None:
                if key in (b'q', b'Q'):
                    break
                if key in (b'\n', b'\r'):
                    if live:
                        live.stop()  # 마이크를 녹화에 넘긴다
                    try:
                        state['take'] = take = Take(directory, base, args, device, sim)
                    except Exception as error:
                        print('!! 녹화 시작 실패: %s' % error, flush=True)
                        prompt()
                        continue
                    print('● 녹화 시작: %s%s | Enter: 지금 저장 | q: 저장 후 종료' % (
                        take.prefix.name, ' (%g초 후 자동 저장)' % args.duration if args.duration else ''),
                        flush=True)
                    next_status = now + 1
                elif live:
                    live.tick(now)
                continue
            reason = None
            if key in (b'q', b'Q'):
                reason = 'q'
                quit_event.set()
            elif key in (b'\n', b'\r'):
                reason = 'enter'
            if take.audio_ok is None and take.audio.first.is_set():
                take.audio_ok = now
                take.events.append((now, 'audio_ok'))
            if (reason is None and take.audio_ok is None and not take.audio.samples and take.audio_dead()
                    and take.audio_retries < 10 and now - take.started < 8):
                take.retry_audio()
                continue
            if reason is None:
                if take.audio_dead():
                    reason = 'error: SSH/오디오 스트림 종료: ' + take.audio.error
                elif take.audio_ok is None and now - take.started > 10:
                    reason = 'error: 10초 동안 오디오 수신 없음'
                elif args.duration and take.audio_ok is not None and now - take.audio_ok >= args.duration:
                    reason = 'duration %gs' % args.duration
            if reason is None:
                if now >= next_status:
                    print(take.status(now), flush=True)
                    next_status = now + 5
                continue
            state['take'] = None
            print(take.status(now), flush=True)
            take.finish(reason)
            if not quit_event.is_set():
                prompt()
        if state['take'] is not None:  # Ctrl+C / SIGTERM 중 녹화
            take, state['take'] = state['take'], None
            take.finish('signal')
    finally:
        quit_event.set()
        if live:
            live.stop()
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, terminal)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        for thread in threads:
            thread.join(timeout=2)
        if sim:
            sim.close()
        if command_receiver:
            command_receiver.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
        print('세션 종료', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
