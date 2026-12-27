"""Bounded latest-state reads over the pinned LogosDeploy binary wire ABI."""


VELOCITY_PREFIX = b"G1V1"


def latest_state_io(robot_config):
    """CONFLATE already retains the newest sample; decode at most one per tick.

    Draining a live 200Hz feed until it becomes empty can extend a 50Hz control
    tick under load. Keep the upstream conversion, command path and cached-state
    contract, with no changes to feedback or watchdog deadlines.
    """
    import time
    import zmq
    from loguru import logger
    from sim2real.rl_policy.robot_io.zmq import ZMQRobotIO
    from sim2real.utils.common import LowCmdMessage, LowStateMessage

    class LatestStateIO(ZMQRobotIO):
        def write_velocity_command(self, q, dq, tau, kp, kd):
            self._command_sequence += 1
            message = LowCmdMessage(q, dq, tau, kp, kd, source_time_ns=time.monotonic_ns(),
                                    sequence=self._command_sequence)
            try:
                self._command_socket.send(VELOCITY_PREFIX + message.to_bytes(), flags=zmq.DONTWAIT)
            except zmq.Again:
                pass

        def read_state(self):
            try:
                data = self._state_socket.recv(flags=zmq.DONTWAIT)
            except zmq.Again:
                return self._latest_state
            try:
                self._latest_state = self._message_to_state(LowStateMessage.from_bytes(data))
            except Exception as error:
                logger.warning('Failed to decode low state message: {}', error)
            return self._latest_state

    return LatestStateIO(robot_config)
