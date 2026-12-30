import unittest

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR, DBC, NidecAngleParams

DBC_NAME = DBC[CAR.HONDA_CIVIC][Bus.pt]


class Civic:
  """The car interface against an EPS with (or without) the angle mode"""
  def __init__(self, angle=True, eps_angle=True):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    if angle:
      CarInterface.enable_nidec_angle(CP)
    self.CI, self.packer = CarInterface(CP), CANPacker(DBC_NAME)
    self.parser = CANParser(DBC_NAME, [("STEERING_CONTROL", 100)], 0)
    self.eps_angle, self.mode, self.t = eps_angle, False, 0
    self.angle, self.driver, self.speed = 0.0, 0, 10.0
    self.cmd = None

  def step(self, target, active=True, n=1):
    for _ in range(n):
      self.t += 10_000_000
      kph = self.speed * 3.6
      msgs = [self.packer.make_can_msg("STEER_STATUS", 0, {"STEER_TORQUE_SENSOR": self.driver, "ANGLE_MODE_ACTIVE": self.mode}),
              self.packer.make_can_msg("STEERING_SENSORS", 0, {"STEER_ANGLE": self.angle}),
              self.packer.make_can_msg("ENGINE_DATA", 0, {"XMISSION_SPEED": kph}),
              self.packer.make_can_msg("WHEEL_SPEEDS", 0, {f"WHEEL_SPEED_{w}": kph for w in ("FL", "FR", "RL", "RR")})]
      self.CS = self.CI.update([(self.t, msgs)])
      CC = structs.CarControl()
      CC.enabled, CC.latActive, CC.actuators.steeringAngleDeg = active, active, float(target)
      self.out, sends = self.CI.apply(CC.as_reader() if hasattr(CC, "as_reader") else CC, self.t)
      self.parser.update([(self.t, [m for m in sends if m[0] == 0xE4])])
      self.cmd = dict(self.parser.vl["STEERING_CONTROL"])
      self.mode = self.eps_angle and bool(self.cmd["ANGLE_MODE"])
    return self.cmd


class TestNidecAngle(unittest.TestCase):
  def test_off_is_upstream(self):
    c = Civic(angle=False)
    assert c.CI.CP.safetyConfigs[-1].safetyParam == 0
    assert c.CI.CP.steerControlType == structs.CarParams.SteerControlType.torque
    assert not c.step(10, n=100)["ANGLE_MODE"]
    assert not c.CS.steerFaultTemporary

  def test_reaches_the_target(self):
    # STEER_TORQUE has the sign and unit of the raw STEER_ANGLE: 0.1 deg, right is positive. openpilot's angles are left positive
    for target in (20, -20):
      c = Civic()
      cmd = c.step(target, n=200)
      assert cmd["ANGLE_MODE"] and cmd["STEER_TORQUE_REQUEST"] and cmd["STEER_TORQUE"] == -10 * target
      assert c.out.steeringAngleDeg == target
      assert not c.CS.steerFaultTemporary

  def test_no_steering_without_the_eps_confirming(self):
    c = Civic(eps_angle=False)
    for i in range(200):
      cmd = c.step(20)
      # asks for the mode, never for an angle: this EPS would take it for a torque
      assert cmd["ANGLE_MODE"] and not cmd["STEER_TORQUE_REQUEST"] and cmd["STEER_TORQUE"] == 0
      # and says so, but not while the EPS may still answer
      assert c.CS.steerFaultTemporary == (i > NidecAngleParams.CONFIRM_FRAMES)

  def test_not_active(self):
    c = Civic()
    c.angle = 15.0
    cmd = c.step(20, active=False, n=100)
    assert cmd["ANGLE_MODE"] and not cmd["STEER_TORQUE_REQUEST"] and cmd["STEER_TORQUE"] == 0
    assert not c.CS.steerFaultTemporary
    # picks up from where the wheel is
    cmd = c.step(20)
    assert cmd["STEER_TORQUE_REQUEST"] and abs(cmd["STEER_TORQUE"] + 150) <= 10 * NidecAngleParams.ANGLE_LIMITS.MAX_ANGLE_RATE

  def test_driver_override(self):
    for sign in [-1, 1]:
      with self.subTest(sign=sign):
        c = Civic()
        c.step(0, n=100)
        c.driver = sign * (NidecAngleParams.DRIVER_OVERRIDE + 100)
        assert c.step(0, n=NidecAngleParams.DRIVER_OVERRIDE_FRAMES - 1)["STEER_TORQUE_REQUEST"]
        assert not c.step(0)["STEER_TORQUE_REQUEST"]
        # a lighter hand still counts as a hand
        c.driver = sign * (NidecAngleParams.DRIVER_RELEASED + 100)
        assert not c.step(0, n=200)["STEER_TORQUE_REQUEST"]
        c.driver, c.angle = 0, 30.0
        assert not c.step(0, n=NidecAngleParams.DRIVER_RELEASED_FRAMES - 1)["STEER_TORQUE_REQUEST"]
        cmd = c.step(0)
        assert cmd["STEER_TORQUE_REQUEST"] and -300 <= cmd["STEER_TORQUE"] < -250

  def test_waits_while_the_wheel_is_beyond_the_limits(self):
    c = Civic()
    c.speed = 30.0
    c.step(0, active=False, n=100)
    c.angle = 60.0
    assert not c.step(0, n=50)["STEER_TORQUE_REQUEST"]
    c.angle = 5.0
    assert c.step(0)["STEER_TORQUE_REQUEST"]
