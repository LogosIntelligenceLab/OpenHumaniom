"""Owned G1 HG transport for the LogosDeploy v1.3 wire ABI.

This transport retains the deployed SDK2 channel ordering and 200 Hz pump.
Messages retain the deployed HG wire contract; no external sidecar is loaded.
Only the explicit guarded subprocess may construct this class.
"""

import time


class RealBridge:
    def __init__(self, robot_cfg, *, rate_hz=200, interface):
        # Keep imports lazy: importing the deployment package must not create DDS.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC
        from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
        from sim2real.utils.common import UNITREE_LEGGED_CONST
        import zmq

        self.robot_cfg, self.dt = robot_cfg, 1. / rate_hz
        ChannelFactoryInitialize(robot_cfg.domain_id, interface)
        self.low_state_unitree_sub = ChannelSubscriber('rt/lowstate', LowState_)
        self.low_state_unitree_sub.Init(handler=None, queueLen=0)
        self.low_cmd_unitree_pub = ChannelPublisher('rt/lowcmd', LowCmd_)
        self.low_cmd_unitree_pub.Init()
        self.low_cmd, self.crc = unitree_hg_msg_dds__LowCmd_(), CRC()
        self.low_cmd.mode_machine = UNITREE_LEGGED_CONST['MODE_MACHINE']
        self.low_cmd.mode_pr = UNITREE_LEGGED_CONST['MODE_PR']
        for command in self.low_cmd.motor_cmd:
            command.mode = 1
            command.q, command.dq = UNITREE_LEGGED_CONST['PosStopF'], UNITREE_LEGGED_CONST['VelStopF']
            command.kp = command.kd = command.tau = 0.

        context = zmq.Context.instance()
        self.low_state_zmq_pub = context.socket(zmq.PUB)
        self.low_state_zmq_pub.setsockopt(zmq.SNDHWM, 1)
        self.low_state_zmq_pub.setsockopt(zmq.LINGER, 0)
        self.low_state_zmq_pub.bind(f'tcp://{robot_cfg.low_state_bind_addr}:{robot_cfg.low_state_port}')
        self.low_cmd_zmq_sub = context.socket(zmq.SUB)
        self.low_cmd_zmq_sub.setsockopt(zmq.SUBSCRIBE, b'')
        self.low_cmd_zmq_sub.setsockopt(zmq.CONFLATE, 1)
        self.low_cmd_zmq_sub.setsockopt(zmq.RCVTIMEO, 0)
        self.low_cmd_zmq_sub.setsockopt(zmq.LINGER, 0)
        self.low_cmd_zmq_sub.connect(f'tcp://{robot_cfg.low_cmd_host}:{robot_cfg.low_cmd_port}')

        self.msc = MotionSwitcherClient()
        self.msc.SetTimeout(5.)
        self.msc.Init()
        status, result = self.msc.CheckMode()
        print(status, result, flush=True)
        while result is not None and result['name']:
            self.msc.ReleaseMode()
            status, result = self.msc.CheckMode()
            print(status, result, flush=True)
            time.sleep(1.)

    def run(self):
        print('G1_BRIDGE_RUNNING: LogosDeploy v1.3 ABI; SDK2 HG transport.', flush=True)
        try:
            while True:
                started = time.monotonic()
                self._step()
                time.sleep(max(0., self.dt - (time.monotonic() - started)))
        except KeyboardInterrupt:
            pass
        finally:
            print('G1_BRIDGE_STOPPED', flush=True)
