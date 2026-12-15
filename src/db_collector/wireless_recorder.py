"""Host-side START-button recorder. The controller inherits the foreground terminal."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import wave

import numpy as np

from sync_record_rl import DiskStream, FS, PcmCapture, PcmFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from db_preprocessing.scripts.leg_odometry import (
    LEGS, MAX_FRAME_GAP_MS, MAX_PAIR_DIFFERENCE_MPS, MIN_FORCE, estimate_leg_odometry,
)

DATA = Path(__file__).resolve().parents[2] / 'scripts/wireless_control/data'
MAX_MEASURED_AGE = .1
SCHEMA = np.dtype([
    ('policy_t', '<f8'), ('sequence', '<i8'), ('vx_limit', '<f8'),
    ('requested_cmd', '<f8', 3), ('policy_cmd', '<f8', 3),
    ('measured_t', '<f8'), ('measured_stamp_ns', '<i8'), ('measured_velocity', '<f8', 3),
    ('measured_yaw', '<f8'), ('measured_valid', '?'),
    ('ls_tick', '<i8'), ('ls_q', '<f4', 12), ('ls_dq', '<f4', 12),
    ('ls_ff', '<f4', 4), ('ls_gyro', '<f4', 3),
])


class Microphone(PcmCapture):
    """Keep a short RAM pre-roll so SSH setup and button delivery do not cut off the start."""
    def __init__(self, host, device):
        super().__init__(host, device)
        self.recent = deque()
        self.sink = None
        self.condition = threading.Condition()

    def on_pcm(self, arrived, data):
        with self.condition:
            self.recent.append((arrived, data))
            while self.recent[0][0] < arrived - 1.:
                self.recent.popleft()
            if self.sink is not None:
                self.sink.on_pcm(arrived, data)
            self.condition.notify_all()

    def attach(self, sink, start):
        with self.condition:
            for arrived, data in self.recent:
                if arrived >= start - .1:
                    sink.on_pcm(arrived, data)
            self.sink = sink

    def detach(self, end):
        with self.condition:
            self.condition.wait_for(lambda: self.recent and self.recent[-1][0] >= end + .02, timeout=.12)
            self.sink = None


def new_directory(root, model, limit):
    root.mkdir(parents=True, exist_ok=True)
    speed = np.format_float_positional(limit, trim='k', min_digits=2)
    prefix = f'{Path(model).stem}_vxlim_{speed}_'
    numbers = [int(p.name[len(prefix):]) for p in root.glob('*')
               if p.name.startswith(prefix) and p.name[len(prefix):].isascii() and p.name[len(prefix):].isdigit()]
    number = max(numbers, default=0) + 1
    while True:
        path = root / f'{prefix}{number:03d}'
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def write_metadata(path, data):
    tmp = path / 'metadata.json.tmp'
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path / 'metadata.json')


class Take:
    def __init__(self, root, packet, mic, device):
        self.path = new_directory(root, packet['model'], packet['start_limit'])
        self.start = packet['transition']
        self.last_t = self.start
        self.id = packet['take_id']
        self.meta = dict(status='recording', model=packet['model'], checkpoint_sha256=packet['checkpoint_sha256'],
                         condition=packet['condition'], execute=packet['execute'], start_monotonic=self.start,
                         start_vx_limit=packet['start_limit'], clock='PC monotonic seconds',
                         axes=['vx [m/s]', 'vy [m/s]', 'wz [rad/s]'], measured_source='/sportmodestate',
                         measured_fields=['velocity[0]', 'velocity[1]', 'yaw_speed'],
                         measured_max_age_s=MAX_MEASURED_AGE, mic_host=mic.host or 'local', mic_device=device,
                         sample_rate_hz=FS,
                         leg_odom=dict(source='/lowstate', frame='body', units='m/s',
                                       legs=list(LEGS), joints_per_leg=['hip', 'thigh', 'calf'],
                                       tick_unit='ms', min_raw_foot_force=MIN_FORCE,
                                       min_consecutive_loaded_frames=2, min_stance_feet=2,
                                       max_frame_gap_ms=MAX_FRAME_GAP_MS,
                                       max_pair_difference_mps=MAX_PAIR_DIFFERENCE_MPS))
        write_metadata(self.path, self.meta)
        self.rows = DiskStream(self.path, 'velocity', SCHEMA)
        self.audio = PcmFile(self.path)
        mic.attach(self.audio, self.start)
        print(f'REC 시작  {self.path}', flush=True)

    def sample(self, p):
        t = p['monotonic']
        measured_t, stamp, velocity, yaw = p['measured'] or (math.nan, -1, None, math.nan)
        valid = velocity is not None and 0 <= t - measured_t <= MAX_MEASURED_AGE
        low = p.get('lowstate') or {}
        self.rows.append((t, p['sequence'], p['vx_limit'], p['requested'], p['velocity'], measured_t, stamp,
                          velocity if valid else (math.nan,) * 3, yaw if valid else math.nan, valid,
                          low.get('tick', -1), low.get('q', math.nan), low.get('dq', math.nan),
                          low.get('ff', math.nan), low.get('gyro', math.nan)))
        self.last_t = max(self.start, t)

    def save(self, end, reason, mic_error):
        # Raw streams and status=recording remain available after an interrupted/failed save.
        try:
            self.audio.close_files()
            self.rows.close()
            rows = self.rows.array()
            pcm, step, t0, arrivals, ends = self.audio.arrays()
            first = min(len(pcm), max(0, math.ceil((self.start - t0) / step)))
            last = min(len(pcm), max(first, math.ceil((end - t0) / step)))
            with wave.open(str(self.path / 'audio.wav.tmp'), 'wb') as wav:
                wav.setparams((1, 2, FS, 0, 'NONE', 'not compressed'))
                for offset in range(first, last, FS * 30):
                    wav.writeframes(pcm[offset:min(last, offset + FS * 30)].tobytes())
            leg_odom = estimate_leg_odometry(rows)
            with (self.path / 'velocity.npz.tmp').open('wb') as out:
                np.savez(out, **{name: rows[name] for name in SCHEMA.names}, **leg_odom,
                         audio_chunk_receive_t=arrivals, audio_chunk_end_sample=ends - first)
            (self.path / 'audio.wav.tmp').replace(self.path / 'audio.wav')
            (self.path / 'velocity.npz.tmp').replace(self.path / 'velocity.npz')
            valid_count = int(rows['measured_valid'].sum())
            leg_valid = int(leg_odom['leg_odom_valid'].sum())
            gaps = int(np.maximum(0, np.diff(rows['sequence']) - 1).sum())
            audio_start = t0 + first * step if last > first else None
            audio_end = t0 + last * step if last > first else None
            audio_complete = audio_start is not None and audio_start <= self.start + .02 and audio_end >= end - .02
            complete = reason in ('START', 'SELECT') and audio_complete and not mic_error and not gaps
            status = 'saved' if complete else 'partial'
            self.meta.update(status=status, end_monotonic=end, stop_reason=reason, command_count=len(rows),
                             missing_policy_steps=gaps, measured_valid_count=valid_count,
                             leg_odom_valid_count=leg_valid, leg_odom_missing_count=len(rows) - leg_valid,
                             measured_missing_count=len(rows) - valid_count, audio_samples=last-first,
                             audio_start_monotonic=audio_start, audio_seconds_per_sample=step,
                             audio_clock='sample clock fitted to PC chunk receipts; includes SSH transport latency',
                             audio_error=mic_error)
            write_metadata(self.path, self.meta)
            for raw in (self.audio.path, self.audio.clock.path, self.rows.path):
                raw.unlink()
            print(f'REC 저장 완료  {self.path}  [{status}]  다리 속도 추정 {leg_valid}/{len(rows)}'
                  f'  Sport 실측 {valid_count}/{len(rows)}', flush=True)
        except Exception as error:
            print(f'REC 저장 실패  {self.path}  원시 파일 보존: {error}', file=sys.stderr, flush=True)


class Recorder:
    def __init__(self, root, mic, device, writer):
        self.root, self.mic, self.device, self.writer = root, mic, device, writer
        self.take = None
        self.sequence = -1
        self.failed_take_id = None

    def finish(self, end, reason):
        if self.take is not None:
            self.mic.detach(end)
            error = self.mic.error
            if self.mic.proc is not None and self.mic.proc.poll() is not None:
                error = error or 'microphone stream disconnected'
            self.writer.submit(self.take.save, end, reason, error)
            self.take = None

    def receive(self, packet):
        if packet.get('kind') != 'go2_policy_command' or 'take_id' not in packet:
            return
        if packet['sequence'] <= self.sequence:
            return
        self.sequence = packet['sequence']
        if self.take and self.take.id != packet['take_id']:
            self.finish(self.take.last_t, 'missed stop packet')
        if packet['recording'] and packet['take_id'] != self.failed_take_id:
            try:
                if self.take is None:
                    self.take = Take(self.root, packet, self.mic, self.device)
                self.take.sample(packet)
            except OSError:
                self.failed_take_id = packet['take_id']
                if self.take:
                    self.finish(self.take.last_t, 'record write failed')
                raise
        elif self.take:
            self.finish(packet['transition'], packet['reason'])

    def listen(self, sock, done):
        while True:
            try:
                data = sock.recv(16384)
            except socket.timeout:
                if done.is_set():
                    break
                continue
            try:
                packet = json.loads(data)
                self.receive(packet)
            except (ValueError, KeyError, TypeError, OSError) as error:
                print(f'REC 수신/기록 오류: {error}', file=sys.stderr, flush=True)
        if self.take:
            self.finish(self.take.last_t, 'controller exited')


def main(command):
    if '--help' in command or '-h' in command:
        return subprocess.call(command)
    if '--check-remote' in command:
        raise ValueError('--record requires policy inference; use dry-run or --execute')
    host = os.environ.get('GO2_MIC_HOST', 'unitree@192.168.123.18') or None
    device = os.environ.get('GO2_MIC_DEVICE', 'plughw:CARD=UMIK1,DEV=0')
    DATA.mkdir(parents=True, exist_ok=True)
    mic = Microphone(host, device)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, ThreadPoolExecutor(max_workers=1) as writer:
        sock.bind(('127.0.0.1', 0))
        sock.settimeout(.1)
        recorder = Recorder(DATA, mic, device, writer)
        done = threading.Event()
        listener = threading.Thread(target=recorder.listen, args=(sock, done))
        try:
            mic.start()
            if not mic.first.wait(8):
                mic.stop()
                raise RuntimeError(f'UMIK-1 오디오 수신 실패 ({host or "local"} {device}): {mic.error}')
            print('REC 준비 완료  READY 이후 START = 기록 시작/저장', flush=True)
            listener.start()
            # Inherit the terminal so Docker and interactive ARM retain their normal behavior.
            with subprocess.Popen([*command, '--record-port', str(sock.getsockname()[1])]) as control:
                def forward(signum, _frame):
                    control.send_signal(signum)
                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, forward)
                return control.wait()
        finally:
            done.set()
            if listener.ident is not None:
                listener.join()
            if not mic.stderr.closed:
                mic.stop()


if __name__ == '__main__':
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(f'REC 오류: {error}')
