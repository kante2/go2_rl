#!/usr/bin/env python3
"""Check the Go2 motion mode, release normal control, or restore it via MotionSwitcher."""
import argparse
import json
import sys
import time

import rclpy
from unitree_api.msg import Request, Response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--restore', action='store_true', help='Restore the normal controller')
    actions.add_argument('--release', action='store_true', help='Release the normal controller for an input check')
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('go2_normal_recovery')
    replies = {}
    pub = node.create_publisher(Request, '/api/motion_switcher/request', 10)
    sub = node.create_subscription(Response, '/api/motion_switcher/response',
                                   lambda msg: replies.update({msg.header.identity.id: msg}), 10)

    def call(api_id, parameter=None, *, response_timeout=8):
        deadline = time.monotonic() + 8
        while not (pub.get_subscription_count() and sub.get_publisher_count()):
            if time.monotonic() >= deadline:
                raise RuntimeError(f'API {api_id}: MotionSwitcher discovery timed out; check the LAN interface')
            rclpy.spin_once(node, timeout_sec=.05)
        req = Request()
        req.header.identity.id = time.time_ns()
        req.header.identity.api_id = api_id
        req.parameter = json.dumps(parameter or {})
        pub.publish(req)
        deadline = time.monotonic() + response_timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.05)
            if req.header.identity.id in replies:
                response = replies.pop(req.header.identity.id)
                if response.header.status.code != 0:
                    raise RuntimeError(f'API {api_id}: code {response.header.status.code}, {response.data}')
                return json.loads(response.data or '{}')
        raise TimeoutError(f'API {api_id}: no matching reply after {response_timeout}s; check the current mode')

    def check_mode():
        try:
            mode = call(1001, response_timeout=3)
        except TimeoutError:
            print('CheckMode: no reply in 3s; retrying the read-only query once.', flush=True)
            mode = call(1001, response_timeout=5)
        if not isinstance(mode, dict) or not isinstance(mode.get('name'), str):
            raise RuntimeError('Invalid CheckMode response')
        return mode

    try:
        mode = check_mode()
        print('Current mode:', mode, flush=True)
        if not (args.restore or args.release):
            return
        target = '' if args.release else 'normal'
        if mode['name'] == target:
            print('NORMAL RELEASED.' if args.release else 'NORMAL RESTORED.', flush=True)
            return
        if mode['name'] not in ('', 'normal'):
            raise RuntimeError('Another named controller is active; no changes made')
        if not sys.stdin.isatty():
            raise RuntimeError('Changing control mode requires an interactive terminal')
        print('Stop other controllers. Support the robot before proceeding; its legs may give way.', flush=True)
        confirmation = 'RELEASE' if args.release else 'NORMAL'
        answer = input(f'Type {confirmation} to confirm: ')
        if answer.strip() != confirmation:
            print(f'Cancelled; no mode change sent. Expected {confirmation!r}, received {ascii(answer[:40])}.')
            return
        if check_mode()['name'] != mode['name']:
            raise RuntimeError('Control mode changed during confirmation; inspect it before retrying')
        if any(info.node_name.startswith('go2_learned_robot_')
               for info in node.get_publishers_info_by_topic('/lowcmd')):
            raise RuntimeError('Learned LowCmd publisher still exists; stop terminal 2 first')
        if args.release:
            call(1003)
        else:
            call(1002, {'name': 'normal'})
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            mode = check_mode()
            if mode['name'] == target:
                print('NORMAL RELEASED.' if args.release else
                      'NORMAL RESTORED. Use the Unitree app/remote to stand up if needed.', flush=True)
                return
            time.sleep(.2)
        raise RuntimeError(f'Mode change requested; expected name={target!r}, last CheckMode: {mode}')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        raise SystemExit(str(error))
