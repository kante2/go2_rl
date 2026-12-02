#!/usr/bin/env python3
"""마이크 소음 dB 실시간 웹 UI (호스트 전용, ROS/DDS 없음 → R2 실로봇 제어에 영향 없음).

두 가지 입력 방식
  mic    (기본)     : 로봇 UMIK-1 마이크를 SSH arecord로 직접 연다.
                      record_session.sh 녹화와 동시에 쓰면 안 된다 (마이크는 한 프로그램만 열 수 있다).
  follow (--follow) : 마이크를 열지 않고, record_session.sh가 녹화 중에 쓰는 임시 audio.raw를 따라 읽는다.
                      녹화(Enter) 중에만 값이 나오고, 녹화가 끝나면 그 녹화의 평균을 표에 남긴다.

표시 값 (levels.py, QPace 학습과 같은 단위)
  로봇 소음 [dB]   : 배경을 뺀 로봇 소음 파워, TARGET_DB와 같은 단위 (dB re FS²/s, A-가중, 미보정)
  전체 레벨 [dB]   : 마이크 전체 A-가중 평균 제곱 (dB re FS²), 배경 −63.2 = 로봇이 서 있을 때
  음압 [dBA]       : 전체 레벨 + 118.0 (UMIK-1 잠정 보정, ±1~3 dB)

로봇 상태 (실로봇 / 시뮬 따로): record_session.sh 가 UDP 9921로 넘긴다 (이 UI는 DDS에 붙지 않는다).
  발 접촉력(FR FL RR RL), 속도(명령·측정), 각속도, 자세. 실로봇 선속도는 RL 제어 중 측정값이 없다.

실행 (저장소 루트):  bash sh_folder/mic_db_ui.sh [--follow] [--target-db -58.2]  → http://localhost:8083
"""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import levels  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[3]
HTML = Path(__file__).with_name('index.html')
BLOCK = int(0.1 * levels.FS)        # 100 ms 레벨 블록
WARMUP_SAMPLES = int(0.25 * levels.FS)  # 필터 시작 과도 응답 제외
LIVE_WINDOW_S = 1.0                 # 큰 숫자: 최근 1초 평균
HISTORY_S = 60.0
BACKGROUND_MEASURE_S = 5.0


def db_or_none(power):
    return round(levels.power_db(power), 2) if power > 0 else None


def robot_or_none(power, background_db):
    value = levels.robot_db(power, background_db)
    return None if value is None else round(value, 2)


class Meter:
    """int16 바이트 → A-가중 100 ms 블록 파워. 스레드 안전 (입력 스레드 1개, HTTP 스레드 여러 개)."""

    def __init__(self, background_db, target_db):
        self.lock = threading.Lock()
        self.background_db = background_db
        self.target_db = target_db
        self.history = deque(maxlen=int(HISTORY_S / 0.1))  # (monotonic, power)
        self.takes = deque(maxlen=12)
        self.status = 'Starting'
        self.take_name = None
        self._restart()
        self.reset_segment()

    def _restart(self):
        self.filter = levels.AWeightFilter()
        self.pending = b''
        self.block = np.empty(0)
        self.skip = WARMUP_SAMPLES

    def restart(self, status):
        """새 오디오 스트림 (재연결, 새 녹화): 필터 상태를 비운다."""
        with self.lock:
            self._restart()
            self.status = status

    def reset_segment(self):
        with self.lock:
            self.segment_start = time.monotonic()
            self.segment_power = 0.0
            self.segment_blocks = 0

    def feed(self, data):
        data = self.pending + data
        size = len(data) // 2 * 2
        self.pending = data[size:]
        y = self.filter.process(np.frombuffer(data[:size], dtype='<i2'))
        if self.skip:
            drop = min(self.skip, len(y))
            y, self.skip = y[drop:], self.skip - drop
        self.block = np.concatenate([self.block, y])
        now = time.monotonic()
        rows = []
        while len(self.block) >= BLOCK:
            rows.append(float(np.mean(self.block[:BLOCK] ** 2)))
            self.block = self.block[BLOCK:]
        if rows:
            with self.lock:
                # 한 번에 여러 블록이 오면 수신 시각을 100 ms 간격으로 거꾸로 나눠 붙인다.
                # 밀린 데이터(녹화 도중 UI 시작 등)는 직전 블록 이후 ~ 지금 사이에 고르게 놓아 시각이 겹치지 않게 한다.
                last = self.history[-1][0] if self.history else now - 0.1 * len(rows)
                start = max(last, now - 0.1 * len(rows))
                for i, power in enumerate(rows):
                    self.history.append((start + (now - start) * (i + 1) / len(rows), power))
                    self.segment_power += power
                    self.segment_blocks += 1
                if not self.status.startswith(('Recording', 'Live')):
                    self.status = 'Receiving'

    def finish_take(self):
        with self.lock:
            if self.take_name and self.segment_blocks:
                power = self.segment_power / self.segment_blocks
                self.takes.appendleft(dict(
                    name=self.take_name, duration=round(self.segment_blocks * 0.1, 1),
                    total_db=db_or_none(power), robot_db=robot_or_none(power, self.background_db),
                    target_db=self.target_db, background_db=self.background_db))
            self.take_name = None

    def measure_background(self):
        with self.lock:
            now = time.monotonic()
            recent = [p for t, p in self.history if now - t <= BACKGROUND_MEASURE_S]
            if len(recent) < 0.8 * BACKGROUND_MEASURE_S / 0.1:
                return False, 'Not enough data in the last %.0f s' % BACKGROUND_MEASURE_S
            self.background_db = round(levels.power_db(float(np.mean(recent))), 2)
            return True, 'Background = %.1f dB' % self.background_db

    def set_background(self, value):
        with self.lock:
            self.background_db = float(value)

    def state(self):
        with self.lock:
            now = time.monotonic()
            history = list(self.history)
            live = [p for t, p in history if now - t <= LIVE_WINDOW_S]
            fresh = bool(history) and now - history[-1][0] < 1.0
            live_power = float(np.mean(live)) if live and fresh else 0.0
            segment = self.segment_power / self.segment_blocks if self.segment_blocks else 0.0
            # 그래프: 100 ms 전체 레벨, 1초 이동 평균 로봇 소음 (파워 평균)
            t, total, robot = [], [], []
            powers = np.array([p for _, p in history])
            window = int(LIVE_WINDOW_S / 0.1)
            run = 0  # 끊김(녹화 사이 등) 뒤에는 이동 평균을 새로 시작한다
            for i, (stamp, power) in enumerate(history):
                if i and stamp - history[i - 1][0] > 0.35:
                    run = i
                if now - stamp > 30.0:
                    continue
                avg = float(np.mean(powers[max(run, i - window + 1):i + 1]))
                t.append(round(stamp - now, 2))
                total.append(db_or_none(power))
                robot.append(robot_or_none(avg, self.background_db))
            return dict(
                status=self.status, fresh=fresh, take=self.take_name,
                background_db=self.background_db, target_db=self.target_db,
                background_robot_db=round(self.background_db + levels.WINDOW_OFFSET_DB, 2),
                live=dict(total_db=db_or_none(live_power), robot_db=robot_or_none(live_power, self.background_db),
                          spl_dba=(round(levels.power_db(live_power) + levels.SPL_OFFSET_DB, 1)
                                   if live_power > 0 else None)),
                segment=dict(duration=round(self.segment_blocks * 0.1, 1),
                             total_db=db_or_none(segment), robot_db=robot_or_none(segment, self.background_db)),
                takes=list(self.takes), history=dict(t=t, total=total, robot=robot),
            )


class MicSource(threading.Thread):
    """로봇 마이크를 SSH arecord로 연다. 끊기면 2초 뒤 다시 연결한다.

    record_session.py와 같은 방식: SSH stdin이 닫히면(이 프로그램 종료) 원격 arecord도 종료되어
    로봇 마이크가 잡힌 채로 남지 않는다.
    """

    def __init__(self, meter, host, device):
        super().__init__(daemon=True)
        self.meter, self.host, self.device = meter, host, device
        self.proc = None
        self.stopped = threading.Event()
        record = shlex.join(['arecord', '-q', '-D', device, '-f', 'S16_LE', '-r', str(levels.FS),
                             '-c', '1', '-t', 'raw', '--period-time=10000', '--buffer-time=100000'])
        self.local = shlex.split(record)
        self.remote = (
            'exec 3<&0; ' + record + ' </dev/null 3<&- & recorder=$!; '
            'trap \'kill "$recorder" 2>/dev/null || :\' HUP INT TERM EXIT; '
            '(cat >/dev/null; kill "$recorder" 2>/dev/null || :) <&3 3<&- >&2 & watcher=$!; '
            'exec 3<&-; wait "$recorder"; status=$?; '
            'kill "$watcher" 2>/dev/null || :; wait "$watcher" 2>/dev/null; '
            'trap - HUP INT TERM EXIT; exit "$status"')

    def run(self):
        where = self.host or 'this PC'
        while not self.stopped.is_set():
            self.meter.restart('Connecting mic (%s, %s)' % (where, self.device))
            command = self.local if self.host is None else [
                'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5', '-o', 'Compression=no',
                '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=3', self.host, self.remote]
            try:
                self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=subprocess.PIPE, bufsize=0)
                while True:
                    data = os.read(self.proc.stdout.fileno(), 65536)
                    if not data:
                        break
                    self.meter.feed(data)
                self.proc.wait(timeout=5)
                error = self.proc.stderr.read().decode(errors='replace').strip().splitlines()
                reason = error[-1] if error else 'exit %s' % self.proc.returncode
            except Exception as exc:  # noqa: BLE001 - 연결 실패도 화면에 표시하고 재시도
                reason = str(exc)
            finally:
                self.close_proc()
            if not self.stopped.is_set():
                self.meter.restart('Mic disconnected: %s — reconnecting in 2 s' % reason[:160])
                self.stopped.wait(2.0)

    def close_proc(self):
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.close()  # 원격 watcher가 arecord를 끝낸다
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                proc.kill()

    def stop(self):
        self.stopped.set()
        self.close_proc()


LIVE_PREFIX = '.live_monitor_'        # record_session.py LiveMonitor (녹화 대기 중 실시간 마이크)
LIVE_CATCHUP_BYTES = 2 * levels.FS      # 모니터 파일은 끝에서 1초(int16) 전부터 읽는다


class FollowSource(threading.Thread):
    """record_session.py 녹화 임시 폴더(<data-dir>/.<이름>_xxxx/audio.raw)를 따라 읽는다. 마이크는 열지 않는다."""

    def __init__(self, meter, directory):
        super().__init__(daemon=True)
        self.meter, self.directory = meter, directory
        self.stopped = threading.Event()

    @staticmethod
    def take_name(folder):
        # mkdtemp가 붙인 "." 접두사와 "_xxxxxxxx" 접미사를 뗀다 → <base>_v<N>_<날짜>_<시각>
        return folder.name[1:].rsplit('_', 1)[0]

    def newest_take(self):
        found = []
        for folder in self.directory.glob('.*_*'):
            audio = folder / 'audio.raw'
            try:
                found.append((audio.stat().st_mtime, audio))
            except OSError:
                continue
        found = [item for item in found if time.time() - item[0] < 3.0]
        return max(found)[1] if found else None

    def run(self):
        idle_status = 'Waiting — is record_session.sh (R4) running? (folder: %s)' % self.directory
        self.meter.restart(idle_status)
        last = None
        while not self.stopped.is_set():
            audio = self.newest_take()
            if audio is None:
                if last is not None:
                    self.meter.restart(idle_status)
                    last = None
                self.stopped.wait(0.1)
                continue
            live = audio.parent.name.startswith(LIVE_PREFIX)
            name = None if live else self.take_name(audio.parent)
            if live:
                self.meter.restart('Live (not recording) — press Enter in R4 to record')
            else:
                self.meter.restart('Recording: %s' % name)
                self.meter.reset_segment()
            self.meter.take_name = name
            last = audio
            try:
                with audio.open('rb') as file:
                    file.seek(max(0, file.seek(0, 2) - LIVE_CATCHUP_BYTES) & ~1 if live else 0)
                    idle = 0.0
                    while not self.stopped.is_set():
                        data = file.read(65536)
                        if data:
                            self.meter.feed(data)
                            idle = 0.0
                            continue
                        # 녹화가 끝나면 record_session이 임시 폴더를 지운다 (또는 쓰기가 멈춘다).
                        if not audio.exists() or idle > 2.0:
                            break
                        self.stopped.wait(0.05)
                        idle += 0.05
            except FileNotFoundError:
                pass
            if name:
                self.meter.finish_take()
                self.meter.restart('Recording finished: %s' % name)

    def stop(self):
        self.stopped.set()


def quat_rotate_inverse(q, v):
    """wxyz 쿼터니언의 역회전: 월드 벡터 → 몸체 좌표."""
    w, x, y, z = q
    u = np.array([x, y, z])
    v = np.asarray(v, dtype=np.float64)
    return v * (2 * w * w - 1) - np.cross(u, v) * 2 * w + u * 2 * np.dot(u, v)


def quat_roll_pitch_deg(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return [math.degrees(roll), math.degrees(pitch)]


class RobotStates(threading.Thread):
    """record_session.py(--ui-port)가 넘기는 실로봇/시뮬 상태를 받는다 (UDP, ROS 없음).

    실로봇: /lowstate 발 접촉력(raw int16), IMU 각속도·자세, R2 정책 명령. RL 제어 중에는
            /sportmodestate가 비어 있어 실제 선속도(vx, vy) 측정값은 없다.
    시뮬:   발 접촉력 |F| [N] + 실로봇 공중 값(8,10,12,9) — 실로봇 raw와 같은 눈금으로 맞춘 값,
            몸체 좌표 선속도·각속도, 자세, 정책 명령.
    """

    HISTORY_S = 10.0
    CHART_HZ = 25.0

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.lock = threading.Lock()
        self.latest = dict(real=None, sim=None)
        self.history = dict(real=deque(), sim=deque())
        self.next_chart = dict(real=0.0, sim=0.0)
        self.error = None
        self.stopped = threading.Event()

    def run(self):
        receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            receiver.bind(('127.0.0.1', self.port))
        except OSError as error:
            self.error = 'UDP %d in use: %s' % (self.port, error)
            return
        receiver.settimeout(0.2)
        while not self.stopped.is_set():
            try:
                payload, _ = receiver.recvfrom(65536)
                packet = json.loads(payload)
                self.add(packet)
            except socket.timeout:
                continue
            except (ValueError, KeyError, TypeError, IndexError):
                continue
        receiver.close()

    def add(self, packet):
        now = time.monotonic()
        if packet.get('kind') == 'real_state':
            side = 'real'
            command = packet.get('command')
            gyro = [float(v) for v in packet['gyro']]
            item = dict(ff=[float(v) for v in packet['ff']], gyro=gyro,
                        rpy_deg=[math.degrees(float(v)) for v in packet['rpy'][:2]],
                        vel_b=None, command=command, live=packet.get('live'),
                        command_age=packet.get('command_age'))
        elif packet.get('kind') == 'sim_state':
            side = 'sim'
            quat = [float(v) for v in packet['quat']]
            item = dict(ff=[float(v) for v in packet['ff']], gyro=[float(v) for v in packet['gyro']],
                        rpy_deg=quat_roll_pitch_deg(quat),
                        vel_b=quat_rotate_inverse(quat, packet['vel_w']).tolist(),
                        command=[float(v) for v in packet['command']], live=None, command_age=0.0,
                        sim_time=float(packet['sim_time']))
        else:
            return
        item['t'] = now
        with self.lock:
            self.latest[side] = item
            if now >= self.next_chart[side]:
                self.next_chart[side] = now + 1.0 / self.CHART_HZ
                history = self.history[side]
                history.append(item)
                while history and now - history[0]['t'] > self.HISTORY_S:
                    history.popleft()

    def state(self):
        now = time.monotonic()
        with self.lock:
            result = dict(port=self.port, error=self.error)
            for side in ('real', 'sim'):
                item = self.latest[side]
                if item is None:
                    result[side] = None
                    continue
                history = [h for h in self.history[side] if now - h['t'] <= self.HISTORY_S]
                rounded = lambda values, d=2: None if values is None else [round(v, d) for v in values]  # noqa: E731
                result[side] = dict(
                    age=round(now - item['t'], 2), fresh=now - item['t'] < 1.0,
                    ff=rounded(item['ff'], 1), gyro=rounded(item['gyro'], 3), rpy_deg=rounded(item['rpy_deg'], 1),
                    vel_b=rounded(item['vel_b'], 3), command=rounded(item['command'], 3), live=item['live'],
                    command_age=None if item['command_age'] is None else round(item['command_age'], 2),
                    sim_time=round(item.get('sim_time', 0.0), 2),
                    history=dict(
                        t=[round(h['t'] - now, 2) for h in history],
                        ff=[rounded(h['ff'], 1) for h in history],
                        vx=[None if h['vel_b'] is None else round(h['vel_b'][0], 3) for h in history],
                        wz=[round(h['gyro'][2], 3) for h in history],
                        cmd_vx=[None if h['command'] is None else round(h['command'][0], 3) for h in history],
                        cmd_wz=[None if h['command'] is None else round(h['command'][2], 3) for h in history]))
            return result

    def stop(self):
        self.stopped.set()


def make_handler(meter, mode, robot):
    page = HTML.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind='application/json; charset=utf-8'):
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                self.send(200, page, 'text/html; charset=utf-8')
            elif self.path == '/state':
                state = meter.state()
                state['mode'] = mode
                state['robot'] = robot.state() if robot else None
                self.send(200, json.dumps(state, allow_nan=False).encode())
            else:
                self.send(404, b'{}')

        def do_POST(self):
            length = int(self.headers.get('Content-Length') or 0)
            body = json.loads(self.rfile.read(length) or b'{}') if length else {}
            if self.path == '/reset':
                meter.reset_segment()
                self.send(200, b'{"ok": true}')
            elif self.path == '/background/measure':
                ok, message = meter.measure_background()
                self.send(200, json.dumps(dict(ok=ok, message=message)).encode())
            elif self.path == '/background/default':
                meter.set_background(levels.BACKGROUND_MEANSQ_DB)
                self.send(200, b'{"ok": true}')
            elif self.path == '/target':
                value = body.get('target_db')
                if value is not None and not (isinstance(value, (int, float)) and math.isfinite(value)):
                    self.send(400, b'{"ok": false}')
                    return
                with meter.lock:
                    meter.target_db = value
                self.send(200, b'{"ok": true}')
            else:
                self.send(404, b'{}')

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--follow', action='store_true',
                        help='record_session.sh 녹화 중인 소리를 따라 읽는다 (마이크를 열지 않음)')
    parser.add_argument('--data-dir', type=Path, default=Path('src/sim_to_real_data/real_sim'),
                        help='--follow: record_session.sh --dir 와 같은 폴더 (프로젝트 기준)')
    parser.add_argument('--host', help='mic: 원격 마이크 SSH 주소 (예: unitree@192.168.123.18). 생략하면 이 PC 마이크')
    parser.add_argument('--card', help='mic: ALSA 카드 이름 (예: UMIK1)')
    parser.add_argument('--device', help='mic: ALSA 장치 전체 이름 (지정하면 --card보다 우선)')
    parser.add_argument('--target-db', type=float, help='목표 소음 [dB] 선 (experiment.sh 의 TARGET_DB)')
    parser.add_argument('--background-db', type=float, default=levels.BACKGROUND_MEANSQ_DB,
                        help='배경 전체 레벨 [dB re FS²] (기본 −63.2: 학습 기준, 로봇이 서 있을 때)')
    parser.add_argument('--web-port', type=int, default=8083)
    parser.add_argument('--state-port', type=int, default=9921,
                        help='record_session.sh 가 넘기는 실로봇/시뮬 상태 UDP 포트 (record_session --ui-port, 0이면 끔)')
    args = parser.parse_args()

    meter = Meter(args.background_db, args.target_db)
    if args.follow:
        directory = args.data_dir if args.data_dir.is_absolute() else PROJECT_ROOT / args.data_dir
        if not directory.is_dir():
            parser.error('녹화 폴더가 없습니다: %s' % directory)
        source, mode = FollowSource(meter, directory), 'follow'
    else:
        device = args.device or ('plughw:CARD=%s,DEV=0' % (args.card or 'Microphone')
                                 if args.card or args.host else 'default')
        source, mode = MicSource(meter, args.host, device), 'mic'
    robot = RobotStates(args.state_port) if args.state_port else None
    server = ThreadingHTTPServer(('127.0.0.1', args.web_port), make_handler(meter, mode, robot))
    source.start()
    if robot:
        robot.start()
    print('마이크 dB UI: http://localhost:%d  (%s)' % (
        args.web_port, '녹화 따라 읽기: %s' % source.directory if args.follow else '마이크 직접: %s' % source.device),
        flush=True)
    if not args.follow:
        print('주의: record_session.sh 녹화와 동시에 쓰지 마세요 (마이크 충돌). 녹화와 함께 볼 때는 --follow.', flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        if robot:
            robot.stop()
        server.server_close()


if __name__ == '__main__':
    main()
