import unittest
from unittest import mock
from typing import Any

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.nidec_long import NidecLongController
from opendbc.car.honda.nidec_pedal import PEDAL_ACCEL, PEDAL_BP, PEDAL_FAULT_FRAMES, PEDAL_MAX, PEDAL_PRESSED, PEDAL_RATE_UP, SPEED_BP, \
                                              NidecPedal, create_pedal_command, pedal_checksum, pedal_coast, pedal_for_accel
from opendbc.car.honda.values import CAR, DBC, CarControllerParams, HondaFlags, HondaSafetyFlags
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py

LongCtrlState = structs.CarControl.Actuators.LongControlState
PARK, REVERSE, NEUTRAL, DRIVE, LOW, SPORT = 1, 2, 3, 4, 7, 10
IDLE = (299, 597)  # raw, the foot off the pedal
UNIT_1, UNIT_2, OFFSET = 0.253984, 0.126992, -83.3  # pedal units per bit


def get_params(car=CAR.HONDA_CIVIC, pedal_len=6, angle=False):
  fingerprint = gen_empty_fingerprint()
  fingerprint[0][0x191] = 8  # GEARBOX_CVT
  if pedal_len is not None:
    fingerprint[0][0x201] = pedal_len
  CP = CarInterface.get_params(car, fingerprint, [], False, False, False)
  if angle:
    CarInterface.enable_nidec_angle(CP)
  return CP


class PedalBoard:
  """What the comma pedal's firmware does with GAS_COMMAND: the larger of command and foot, and only the foot after a fault"""
  STARTUP, TIMEOUT, INVALID = 4, 5, 6

  def __init__(self):
    self.state, self.index, self.silent, self.cmd, self.count = self.STARTUP, 0, 0, (0, 0), 0

  def receive(self, dat):
    assert pedal_checksum(dat) == dat[5]
    raw = int.from_bytes(dat[:2], "big"), int.from_bytes(dat[2:4], "big")
    enable, index = bool(dat[4] & 0x80), dat[4] & 0xF
    if index == (self.index + 1) & 0xF:
      if enable:
        self.cmd = raw
      else:
        self.state = 0 if raw == (0, 0) else self.INVALID
        self.cmd = (0, 0)
      self.silent = 0
    self.index = index

  def step(self):
    self.silent += 1
    if self.silent > 20:
      self.state, self.cmd = self.TIMEOUT, (0, 0)

  def gas(self, foot):
    raw = max(self.cmd[0], foot[0]) if self.state == 0 else foot[0]
    return max(raw * UNIT_1 + OFFSET, 0.0)


class Drive:
  """The car interface with the pedal board and the panda's safety code"""
  def __init__(self, speed=10.0, angle=False):
    self.CP = get_params(angle=angle)
    with mock.patch("opendbc.car.honda.nidec_long.Params", None):  # nothing learned before, and nothing saved
      self.CI: Any = CarInterface(self.CP)
    self.packer = CANPacker(DBC[CAR.HONDA_CIVIC][Bus.pt])
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaNidec, self.CP.safetyConfigs[-1].safetyParam)
    self.safety.init_tests()
    self.board = PedalBoard()
    self.v, self.a, self.frame = speed, 0.0, 0
    self.foot, self.connected = IDLE, True
    self.gear, self.aeb = DRIVE, 0
    self.log = []

  def step(self, accel=0.0, state=LongCtrlState.pid, enabled=True):
    self.frame += 1
    kph = self.v * 3.6
    msgs = [self.packer.make_can_msg("ENGINE_DATA", 0, {"XMISSION_SPEED": kph}),
            self.packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")}),
            self.packer.make_can_msg("SCM_FEEDBACK", 0, {"MAIN_ON": 1}),
            self.packer.make_can_msg(self.CI.CS.gearbox_msg, 0, {"GEAR_SHIFTER": self.gear}),
            self.packer.make_can_msg("BRAKE_COMMAND", 2, {"COMPUTER_BRAKE": self.aeb, "AEB_REQ_1": self.aeb > 0}),
            # the car sees openpilot's gas as well
            self.packer.make_can_msg("POWERTRAIN_DATA", 0, {"PEDAL_GAS": self.board.gas(self.foot)})]
    if self.frame % 2 == 0:
      msgs.append(self.packer.make_can_msg("GAS_SENSOR", 0, {"INTERCEPTOR_GAS": self.foot[0], "INTERCEPTOR_GAS2": self.foot[1],
                                                             "STATE": self.board.state, "COUNTER_PEDAL": self.frame // 2 % 16}))
    self.safety.set_timer(self.frame * 10_000)
    for addr, dat, bus in msgs:
      self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
    self.safety.set_controls_allowed(enabled)

    self.CS = self.CI.update([(self.frame * 10_000_000, msgs)])
    CC = structs.CarControl()
    CC.enabled = enabled
    CC.longActive = enabled and not self.CS.gasPressed
    CC.actuators.accel, CC.actuators.longControlState = float(accel), state
    self.out, sends = self.CI.apply(CC.as_reader(), self.frame * 10_000_000)
    sent = {}
    for addr, dat, bus in sends:
      if addr in (0x1FA, 0x200, 0x30C):
        # the panda lets the camera's emergency braking through instead
        blocked = addr == 0x1FA and self.aeb > 0
        assert self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat)) != blocked, f"{self.frame=} {addr=:#x} {blocked=}"
        sent[addr] = dat
    if 0x200 in sent and self.connected:
      self.board.receive(sent[0x200])
    self.board.step()
    if sent:
      self.log.append((self.frame, sent))
    return self.out

  def run(self, seconds, accel, state=LongCtrlState.pid, **kw):
    first = len(self.log)
    for _ in range(int(seconds * 100)):
      self.step(accel, state, **kw)
      self.a += (accel - self.a) * 0.01 / 0.5
      self.v = max(self.v + self.a * 0.01, 0.0)
    return self.log[first:]


def pedal_raw(log):
  return [int.from_bytes(m[0x200][:2], "big") for _, m in log if 0x200 in m]


STOP_AND_GO = [(4, 0.8, LongCtrlState.pid), (10, -1.8, LongCtrlState.pid), (3, -1.0, LongCtrlState.stopping), (5, 1.2, LongCtrlState.pid)]


class TestNidecPedal(unittest.TestCase):
  def test_detection(self):
    CP = get_params()
    assert CP.flags & HondaFlags.NIDEC_PEDAL and not CP.pcmCruise and CP.openpilotLongitudinalControl
    assert CP.safetyConfigs[-1].safetyParam == HondaSafetyFlags.NIDEC_PEDAL
    assert CarInterface.get_pid_accel_limits(CP, 20., 20.) == (CarControllerParams.NIDEC_ACCEL_MIN, CarControllerParams.NIDEC_ACCEL_MAX)

    # other Hondas have other messages with this address
    for car, pedal_len in ((CAR.HONDA_CIVIC, None), (CAR.HONDA_CIVIC, 8), (CAR.HONDA_CRV, 6), (CAR.ACURA_ILX, 6), (CAR.HONDA_CIVIC_BOSCH, 6)):
      CP = get_params(car, pedal_len)
      assert not CP.flags & HondaFlags.NIDEC_PEDAL and not CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.NIDEC_PEDAL, (car, pedal_len)
      assert CP.pcmCruise

  def test_turned_off_is_like_without_a_pedal(self):
    CP = get_params(angle=True)
    CarInterface.disable_nidec_pedal(CP)
    assert CP.to_dict() == get_params(pedal_len=None, angle=True).to_dict()

  def test_command(self):
    packer = CANPacker(DBC[CAR.HONDA_CIVIC][Bus.pt])
    for i in range(20):
      addr, dat, bus = create_pedal_command(packer, 0, 0.0, i)
      # anything else without the enable bit is a fault
      assert (addr, bus, dat[:5]) == (0x200, 0, bytes([0, 0, 0, 0, i % 16]))
      assert dat[5] == pedal_checksum(dat)
    for gas in (0.5, 20.0, 100.0, PEDAL_MAX):
      _, dat, _ = create_pedal_command(packer, 0, gas, 3)
      assert dat[4] == 0x83 and dat[5] == pedal_checksum(dat)
      self.assertAlmostEqual(int.from_bytes(dat[:2], "big") * UNIT_1 + OFFSET, gas, delta=UNIT_1)
      self.assertAlmostEqual(int.from_bytes(dat[2:4], "big") * UNIT_2 + OFFSET, gas, delta=UNIT_2)
    # crc8 with polynomial 0xD5 over the bytes from last to first, like on the board
    crc = 0xFF
    for b in reversed(dat[:5]):
      crc ^= b
      for _ in range(8):
        crc = ((crc << 1) ^ 0xD5) & 0xFF if crc & 0x80 else crc << 1
    assert crc == dat[5]

  def test_more_gas_never_means_less_accel(self):
    assert (np.diff(PEDAL_ACCEL, axis=0) >= 0).all()
    assert (np.diff(PEDAL_ACCEL, axis=1)[1:, 1:] <= 0.35).all()
    for v in np.linspace(0, 40, 81):
      gas = [pedal_for_accel(a, v) for a in np.linspace(-2, 6, 200)]
      assert gas == sorted(gas) and gas[0] == 0.0 and gas[-1] == PEDAL_MAX
      # the car does what was asked for, where it can
      accel_at = [np.interp(v, SPEED_BP, row) for row in PEDAL_ACCEL]
      for a in np.linspace(pedal_coast(v) + 0.05, accel_at[-1] - 0.05, 20):
        self.assertAlmostEqual(np.interp(pedal_for_accel(a, v), PEDAL_BP, accel_at), a, delta=1e-6)

  def test_pedal_is_pressed_gradually_and_let_go_at_once(self):
    pedal = NidecPedal(0.02)
    last = pedal.update(3.0, 15.0, True)
    assert last <= PEDAL_BP[1] + PEDAL_RATE_UP * 0.02 + 1e-6
    for _ in range(100):
      gas = pedal.update(3.0, 15.0, True)
      assert 0 <= gas - last <= PEDAL_RATE_UP * 0.02 + 1e-6
      last = gas
    assert last > 90
    assert pedal.update(-1.0, 15.0, True) == 0.0
    pedal.update(3.0, 15.0, True)
    assert pedal.update(3.0, 15.0, False) == 0.0

  def test_stop_and_go(self):
    for angle in (False, True):
      d = Drive(angle=angle)
      for seconds, accel, state in STOP_AND_GO:
        log = d.run(seconds, accel, state)
        raw = pedal_raw(log)
        brake = [m[0x1FA][0] << 2 | m[0x1FA][1] >> 6 for _, m in log if 0x1FA in m]
        assert len(raw) == len(brake) == seconds * 50
        assert not any(g and b for g, b in zip(raw, brake, strict=True)), "gas with brake"
        if accel > 0:
          assert min(raw[-100:]) > 400 and max(brake[-100:]) == 0
        else:
          assert max(raw[-50:]) == 0 and min(brake[-50:]) > 0
        # the car's own cruise control isn't asked for anything
        assert all(m[0x30C][:3] == b"\x00\x00\x00" for _, m in log if 0x30C in m)
      assert not d.CS.accFaulted and d.board.state == 0
      assert 0 < d.out.gas < 1

  def test_nothing_when_disengaged(self):
    d = Drive()
    for seconds, accel, state in STOP_AND_GO:
      assert set(pedal_raw(d.run(seconds, accel, state, enabled=False))) == {0}
    assert d.board.state == 0  # ready to go

  def test_the_foot_takes_over(self):
    d = Drive()
    d.run(3, 0.8)
    assert d.board.cmd[0] > 0 and not d.CS.gasPressed
    d.foot = (700, 1400)
    d.run(0.05, 0.8)
    assert d.CS.gasPressed
    assert d.board.cmd == (0, 0) and d.board.state == 0
    assert set(pedal_raw(d.run(1, 0.8))) == {0}
    d.foot = IDLE
    log = d.run(1, 0.8)
    assert not d.CS.gasPressed and pedal_raw(log)[-1] > 0

  def test_no_gas_against_stock_aeb(self):
    d = Drive()
    d.run(3, 0.8)
    assert d.board.cmd[0] > 0
    d.aeb = 200
    log = d.run(1, 0.8)  # openpilot still wants to accelerate
    assert d.CS.stockAeb and set(pedal_raw(log)) == {0} and d.board.cmd == (0, 0) and d.board.state == 0
    d.aeb = 0
    assert pedal_raw(d.run(1, 0.8))[-1] > 0

  def test_gas_only_in_a_forward_gear(self):
    d = Drive()
    for gear, forward in ((DRIVE, True), (NEUTRAL, False), (SPORT, True), (REVERSE, False), (LOW, True), (PARK, False), (0, False)):
      d.gear = gear
      raw = pedal_raw(d.run(1, 0.8))
      assert (raw[-1] > 0) == forward and (forward or set(raw) == {0}), gear

  def test_what_the_brake_learned_is_not_gas(self):
    d = Drive()
    d.run(3, -1.5)
    long = d.CI.CC.nidec_long
    long.nidec_pid.i = 0.4  # weak brakes
    d.run(0.2, 1.0)
    assert long.apply_brake_last == 0 and abs(long.nidec_pid.i) < 0.05

  def test_openpilots_gas_is_not_the_foot(self):
    d = Drive()
    d.run(4, 1.5)
    assert d.board.gas(IDLE) > 20 and not d.CS.gasPressed
    # at rest it reads about 448
    for foot, pressed in (((PEDAL_PRESSED, PEDAL_PRESSED + 1), False), ((PEDAL_PRESSED + 1, PEDAL_PRESSED + 1), True)):
      d.foot = foot
      d.run(0.05, 0.0)
      assert d.CS.gasPressed == pressed

  def test_fault(self):
    d = Drive()
    d.run(3, 0.8)
    assert not d.CS.accFaulted
    d.connected = False
    log = d.run(0.5, 0.8)
    assert d.board.state == PedalBoard.TIMEOUT
    # a command without gas is what clears it, so there's none until then
    assert set(pedal_raw(log)[-5:]) == {0} and not d.CS.accFaulted
    d.run(PEDAL_FAULT_FRAMES / 100, 0.8)
    assert d.CS.accFaulted
    d.connected = True
    d.run(1, 0.8)
    assert d.board.state == 0 and not d.CS.accFaulted and d.board.cmd[0] > 0

  def test_cruise_control_gas_learns_nothing(self):
    CP = get_params()
    controller = NidecLongController(CP, CarControllerParams(CP))
    gas_keys = [k for k in controller.learned_values() if "brake" not in k and "creep" not in k and "coast" not in k]
    assert len(gas_keys) > 3
    d = Drive()
    long = d.CI.CC.nidec_long
    before = {k: v for k, v in long.learned_values().items() if k in gas_keys}
    for seconds, accel, state in STOP_AND_GO * 2:
      d.run(seconds, accel, state)
    after = {k: v for k, v in long.learned_values().items() if k in gas_keys}
    assert str(before) == str(after)


if __name__ == "__main__":
  unittest.main()
