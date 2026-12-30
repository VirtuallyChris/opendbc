import unittest
from typing import Any

import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, NidecAngleParams
from opendbc.car.structs import CarParams
from opendbc.safety.tests.libsafety import libsafety_py

BLOCKED = 192  # pandad adds it to the bus of a message the panda blocked


class Drive:
  """The car interface against the panda's safety code. Messages get lost on the way, blocked ones come back `latency` frames later"""
  def __init__(self, speed, latency):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CarInterface.enable_nidec_angle(CP)
    self.CI: Any = CarInterface(CP)
    self.packer = CANPacker(DBC[CAR.HONDA_CIVIC][Bus.pt])
    self.safety = libsafety_py.libsafety
    self.safety.set_safety_hooks(CarParams.SafetyModel.hondaNidec, CP.safetyConfigs[-1].safetyParam)
    self.safety.init_tests()
    self.speed, self.latency = speed, latency
    self.wheel, self.driver, self.frame = 0.0, 0, 0
    self.controls_allowed = True
    self.returning = []
    self.blocked, self.steering, self.resyncs, self.faults = [], [], 0, 0

  def step(self, desired, active=True, lost=False):
    self.frame += 1
    kph = self.speed * 3.6
    msgs = [self.packer.make_can_msg("STEER_STATUS", 0, {"STEER_TORQUE_SENSOR": self.driver, "ANGLE_MODE_ACTIVE": True}),
            self.packer.make_can_msg("STEERING_SENSORS", 0, {"STEER_ANGLE": self.wheel}),
            self.packer.make_can_msg("ENGINE_DATA", 0, {"XMISSION_SPEED": kph}),
            self.packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")})]
    self.safety.set_timer(self.frame * 10_000)
    for addr, dat, bus in msgs:
      self.safety.safety_rx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
    self.safety.set_controls_allowed(self.controls_allowed)
    msgs += [m for f, m in self.returning if f == self.frame]

    self.CS = self.CI.update([(self.frame * 10_000_000, msgs)])
    assert self.CI.can_parsers[Bus.loopback].can_valid and not self.CI.can_parsers[Bus.loopback].bus_timeout
    self.resyncs += self.CI.CS.steer_resync
    self.faults += self.CS.steerFaultTemporary
    CC = structs.CarControl()
    CC.enabled, CC.latActive = active, active and not self.CS.steerFaultTemporary
    CC.actuators.steeringAngleDeg = float(desired)
    self.out, sends = self.CI.apply(CC.as_reader(), self.frame * 10_000_000)
    addr, dat, bus = next(m for m in sends if m[0] == 0xE4)
    request, value = bool(dat[2] & 0x80), int.from_bytes(dat[:2], "big", signed=True)
    ok = True
    if not lost:
      ok = self.safety.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
      if not ok:
        self.returning.append((self.frame + self.latency, (addr, dat, bus + BLOCKED)))
    self.blocked.append(not ok)
    self.steering.append(request and ok and not lost)
    if self.steering[-1]:
      self.wheel += float(np.clip(value / 10 - self.wheel, -2, 2))
    return value


def full_rate(i):
  """asks for more than the limits allow, back and forth"""
  return 300 * (-1 if (i // 40) % 2 else 1)


class TestSteerResync(unittest.TestCase):
  def check_steering_comes_back_after_lost_messages(self, speed):
    for latency in [1, 2, 3, 6, 12]:
      with self.subTest(latency=latency):
        blocked_once = 0
        for lost in (1, 2, 3, 6):
          for at in range(100, 141, 5):
            d = Drive(speed, latency)
            for i in range(300):
              d.step(full_rate(i), lost=at <= i < at + lost)
            assert not any(d.blocked[:100])
            blocked_once += any(d.blocked)
            # the messages sent before the first blocked one was back, and at most one more start
            assert sum(d.blocked) <= 2 * latency + 2, (lost, at)
            assert all(d.steering[at + lost + 2 * NidecAngleParams.RESYNC_FRAMES:]), (lost, at)
            assert not d.faults
        assert blocked_once > 5  # or this tests nothing

  def test_steering_comes_back_after_lost_messages_walking_speed(self):
    self.check_steering_comes_back_after_lost_messages(3.0)

  def test_steering_comes_back_after_lost_messages_city_speed(self):
    self.check_steering_comes_back_after_lost_messages(12.0)

  def test_steering_comes_back_after_lost_messages_highway_speed(self):
    self.check_steering_comes_back_after_lost_messages(30.0)

  def test_steering_through_random_loss(self):
    for latency in [1, 2]:
      with self.subTest(latency=latency):
        rng = np.random.default_rng(0)
        for speed in (3., 12., 30.):
          d = Drive(speed, latency)
          for i in range(3000):
            d.step(full_rate(i), lost=rng.random() < 0.02)
          assert d.resyncs > 5 and not d.faults
          assert sum(d.steering) > 0.8 * len(d.steering)
          # never away for long
          longest = max(len(s) for s in "".join("1" if s else "0" for s in d.steering).split("1"))
          assert longest <= 25

  def test_no_resync_without_loss(self):
    d = Drive(12., 2)
    for i in range(1000):
      d.step(full_rate(i), active=i % 200 > 20)
    assert not d.resyncs and not any(d.blocked)

  def test_alert_when_the_panda_keeps_blocking(self):
    d = Drive(12., 2)
    for _ in range(100):
      d.step(5)
    # the driver brakes: the panda is a few frames ahead of openpilot
    d.controls_allowed = False
    for _ in range(5):
      d.step(5)
    for _ in range(50):
      d.step(0, active=False)
    assert any(d.blocked) and not d.faults
    # the panda doesn't let openpilot steer at all, and openpilot thinks it does
    for _ in range(NidecAngleParams.BLOCKED_FAULT):
      d.step(5)
    assert d.faults
    # and it goes away once the messages get through again
    d.controls_allowed = True
    for _ in range(NidecAngleParams.BLOCKED_FAULT + 10):
      d.step(5)
    assert not d.CS.steerFaultTemporary and d.steering[-1]

  def test_blocked_messages_that_did_not_steer_are_ignored(self):
    # while the car starts the panda blocks everything
    d = Drive(0., 2)
    d.safety.set_safety_hooks(CarParams.SafetyModel.noOutput, 0)
    for _ in range(200):
      d.step(0, active=False)
    assert all(d.blocked) and not d.resyncs and not d.faults
