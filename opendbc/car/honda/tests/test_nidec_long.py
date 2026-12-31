import json
import math
import unittest
from collections import defaultdict
from typing import Any
from unittest.mock import patch

from opendbc.car import DT_CTRL, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.nidec_long import LEARNED_VERSION, LEARNED_WRONG_IN_V1, NIDEC_AVERAGE_FACTOR_MIN, NIDEC_BRAKE_EASE_SHARE, \
                                            NIDEC_BREAK_WAIT_TICKS, NIDEC_GAS_BANDS, NIDEC_GAS_PID_REF_DELAY_S, NIDEC_LAUNCH_GAS_TOP, NIDEC_LAUNCH_KICK_TICKS, \
                                            NIDEC_PID_POS_LIMIT, NIDEC_SPEED_BANDS, \
                                            NIDEC_TAP_HOLD_TICKS, PLAN_T_IDXS, LearnedStore, NidecLongController, migrate
from opendbc.car.honda.nidec_long_helpers import NIDEC_BRAKE_ACCEL_SCALE, NIDEC_BRAKE_BANDS, NIDEC_REOPEN_LEAD, NIDEC_REOPEN_S, NidecReopen, \
                                                    NidecTapRelease, nidec_throttle_needed
from opendbc.car.honda.values import CAR, CarControllerParams

LongCtrlState = structs.CarControl.Actuators.LongControlState


class FakeCS:
  def __init__(self):
    self.out = structs.CarState.new_message()
    self.out.cruiseState.speed = 30.0
    self.car_gas = 0.0
    self.car_gas_available = True
    self.engine_rpm = 800.0


def drive(controller, plan, enabled=True, gas_pressed_at=()):
  """Run a plan (list of (seconds, accel, longControlState)) through the controller with a first-order plant."""
  CS = FakeCS()
  v, a = 15.0, 0.0
  frame = 0
  out = []
  for duration, accel, state in plan:
    for _ in range(int(duration / DT_CTRL)):
      gas_pressed = frame in gas_pressed_at
      CC = structs.CarControl.new_message()
      CC.enabled = enabled
      CC.longActive = enabled and not gas_pressed
      CC.actuators.accel = accel
      CC.actuators.longControlState = state
      CS.out.vEgo = CS.out.vEgoRaw = v
      CS.out.aEgo = a
      CS.out.standstill = v < 1e-3
      CS.out.gasPressed = gas_pressed
      CS.car_gas = 40.0 if gas_pressed else 0.0
      pcm_speed, pcm_gas, brake_cmd = controller.update(CC, CS, frame, frame % 2 == 0)
      out.append((frame, CC.longActive, gas_pressed, pcm_speed, pcm_gas, brake_cmd))
      a += (accel - a) * DT_CTRL / 0.5
      v = max(v + a * DT_CTRL, 0.0)
      frame += 1
  return out


class PlanSM:
  def __init__(self, accels):
    self.alive, self.updated = {'longitudinalPlan': True}, {'longitudinalPlan': True}
    self.msg = type("P", (), {"accels": accels})()

  def update(self, timeout=0):
    pass

  def __getitem__(self, k):
    return self.msg


def make_controller():
  CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
  return NidecLongController(CP, CarControllerParams(CP))


STOP_AND_GO = [
  (5.0, 0.5, LongCtrlState.pid),
  (8.0, -2.0, LongCtrlState.pid),
  (3.0, -1.0, LongCtrlState.stopping),
  (4.0, 1.0, LongCtrlState.pid),
]


class TestNidecLong(unittest.TestCase):
  def setUp(self):
    # what one test learns must not be stored for the next one
    patcher = patch("opendbc.car.honda.nidec_long.Params", None)
    patcher.start()
    self.addCleanup(patcher.stop)

  def test_wire_stays_in_range_and_never_gas_with_brake(self):
    for frame, _, _, pcm_speed, pcm_gas, brake_cmd in drive(make_controller(), STOP_AND_GO):
      assert math.isfinite(pcm_speed) and 0.0 <= pcm_speed <= 100.0
      assert 0 <= pcm_gas <= CarControllerParams.NIDEC_GAS_MAX
      if brake_cmd is not None:
        apply_brake = brake_cmd[0]
        assert 0 <= apply_brake < CarControllerParams.NIDEC_BRAKE_MAX
        if apply_brake > 0:
          assert pcm_gas == 0 and pcm_speed == 0.0, f"gas with brake at frame {frame}"

  def test_brakes_on_a_negative_plan_and_drives_on_a_positive_one(self):
    out = drive(make_controller(), STOP_AND_GO)
    braking = [b[0] for f, *_, b in out if b is not None and 500 <= f < 1300]
    launch_gas = [g for f, _, _, _, g, _ in out if f >= 1700]
    assert max(braking) > 0
    assert max(launch_gas) > 0

  def test_nothing_on_the_wire_when_disengaged(self):
    for *_, pcm_speed, pcm_gas, brake_cmd in drive(make_controller(), STOP_AND_GO, enabled=False):
      assert pcm_speed == 0.0 and pcm_gas == 0
      assert brake_cmd is None or brake_cmd[0] == 0

  def test_gas_override_mirrors_the_pedal_and_never_brakes(self):
    out = drive(make_controller(), STOP_AND_GO, gas_pressed_at=set(range(300, 400)))
    for _, _, gas_pressed, _, pcm_gas, brake_cmd in out:
      if gas_pressed:
        assert pcm_gas > 0
        assert brake_cmd is None or brake_cmd[0] == 0

  def test_no_brake_while_the_plan_accelerates(self):
    # a car far ahead of a modest positive plan: the integral may cut the gas, never brake
    controller = make_controller()
    CS = FakeCS()
    for i in range(600):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = 0.3
      CC.actuators.longControlState = LongCtrlState.pid
      CS.out.vEgo = CS.out.vEgoRaw = 12.0
      CS.out.aEgo = 1.6
      _, _, brake_cmd = controller.update(CC, CS, i, i % 2 == 0)
      assert brake_cmd is None or brake_cmd[0] == 0, f"braked at frame {i}"

  def test_gas_leads_a_rising_plan(self):
    def gas_after(plan_sm):
      controller = make_controller()
      controller.plan_sm = plan_sm
      CS = FakeCS()
      for i in range(300):
        CC = structs.CarControl.new_message()
        CC.enabled = CC.longActive = True
        CC.actuators.accel = 0.3
        CC.actuators.longControlState = LongCtrlState.pid
        CS.out.vEgo = CS.out.vEgoRaw = 15.0
        CS.out.aEgo = 0.3
        pcm_speed, pcm_gas, _ = controller.update(CC, CS, i, i % 2 == 0)
      return pcm_speed, pcm_gas, controller.gas_lookahead

    T = [10.0 * (k / 32) ** 2 for k in range(17)]
    flat = gas_after(PlanSM([0.3] * 17))
    rising = gas_after(PlanSM([0.3 + 0.8 * t for t in T]))
    assert flat[2] == 0.0
    assert 0.4 < rising[2] <= 1.0  # planned change from the actuator delay to the lookahead time
    assert rising[0] > flat[0] and rising[1] > flat[1]
    assert gas_after(None)[2] == 0.0  # no plan: no lookahead

  def test_the_gas_integral_waits_for_the_car_to_answer(self):
    # the car answers the gas ~1.2 s late: a car that does exactly that has no error to integrate, at any speed
    for v in (8.0, 15.0, 30.0):
      controller = make_controller()
      CS = FakeCS()
      CS.out.vEgo = CS.out.vEgoRaw = v
      late = round(NIDEC_GAS_PID_REF_DELAY_S / DT_CTRL)
      plan = [0.2] * 300 + [1.0] * 400
      for i, accel in enumerate(plan):
        CC = structs.CarControl.new_message()
        CC.enabled = CC.longActive = i > 0  # the reference starts at the car's own accel
        CC.actuators.accel = accel
        CC.actuators.longControlState = LongCtrlState.pid
        CS.out.aEgo = plan[max(i - late, 0)]
        controller.update(CC, CS, i, i % 2 == 0)
      assert abs(controller.nidec_pid_factor) < 0.05

  def test_release_boost_only_on_hard_launches(self):
    def gas_after_release(accel):
      controller = make_controller()
      controller.plan_sm = None  # the plan is set by hand below
      CS = FakeCS()
      CS.out.vEgo = CS.out.vEgoRaw = 3.0
      gas = []
      for i in range(200):
        braking = i < 100
        CC = structs.CarControl.new_message()
        CC.enabled = CC.longActive = True
        CC.actuators.accel = -1.5 if braking else accel
        CC.actuators.longControlState = LongCtrlState.pid
        CS.out.aEgo = -1.5 if braking else 0.0
        controller.plan_accel = CC.actuators.accel
        controller.plan_accel_rising = not braking
        _, pcm_gas, _ = controller.update(CC, CS, i, i % 2 == 0)
        gas.append(pcm_gas)
      assert controller.nidec_gas_boost  # armed either way
      return max(gas[100:])

    assert gas_after_release(1.5) == CarControllerParams.NIDEC_GAS_MAX
    assert gas_after_release(0.3) < CarControllerParams.NIDEC_GAS_MAX

  def test_stopped_on_an_uphill_the_brake_holds_the_grade(self):
    def held_brake(pitch, accel):
      controller = make_controller()
      CS = FakeCS()  # standing still
      for i in range(200):
        CC = structs.CarControl.new_message()
        CC.enabled = CC.longActive = True
        CC.orientationNED = [0.0, pitch, 0.0]
        CC.actuators.accel = accel
        CC.actuators.longControlState = LongCtrlState.pid
        _, _, brake_cmd = controller.update(CC, CS, i, i % 2 == 0)
        if brake_cmd is not None:
          brake = brake_cmd[0] / CarControllerParams.NIDEC_BRAKE_MAX * NIDEC_BRAKE_ACCEL_SCALE
      return brake

    for grade in (0.05, 0.10, 0.15):
      assert held_brake(math.atan(grade), -0.1) > 9.81 * grade
      assert held_brake(math.atan(grade), 1.0) == 0.0  # a plan to go releases it

  @staticmethod
  def brakes(accels, v=12.0):
    """Wire brake counts for a 100 Hz accel request, the car doing as asked."""
    controller = make_controller()
    CS = FakeCS()
    CS.out.vEgo = CS.out.vEgoRaw = v
    out = []
    for i, accel in enumerate(accels):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = accel
      CC.actuators.longControlState = LongCtrlState.pid
      CS.out.aEgo = accel
      _, _, brake_cmd = controller.update(CC, CS, i, i % 2 == 0)
      if brake_cmd is not None:
        out.append(brake_cmd[0])
    return out

  def test_the_brake_follows_a_plan_that_turns_around(self):
    # 0.1 m/s2 up and down over 2 s is five counts: inside upstream's dead band, which held the command flat
    wave = [-1.4 - 0.1 * (1 - abs((i % 200) / 100 - 1)) for i in range(1000)]
    out = self.brakes([-1.4] * 300 + wave)[200:]
    flat = longest = 0
    for a, b in zip(out, out[1:], strict=False):
      assert abs(b - a) <= 1
      flat = flat + 1 if a == b else 0
      longest = max(longest, flat)
    assert longest * 2 * DT_CTRL < 0.8

  def test_the_brake_is_off_at_once_when_the_plan_is_to_go(self):
    out = self.brakes([-1.5] * 300 + [0.5] * 40)
    assert out[149] > 0
    assert out[-1] == 0
    assert out[155] < out[149]

  def test_a_light_brake_is_off_in_time_for_the_gas(self):
    tap = NidecTapRelease()
    assert tap.update(0.05, True, 7.0, [-0.3, -0.3]) == 0.05
    assert tap.update(0.05, True, 7.0, [-0.3, 0.2]) == 0.0
    assert tap.update(0.05, False, 7.0, [-0.3, 0.05]) == 0.0  # a noisy plan doesn't put it back on
    assert tap.update(0.05, False, 7.0, [-0.3, -0.05]) == 0.05

  def test_only_a_light_brake_comes_off_early(self):
    for brake, braking, v_ego, plan in ((0.3, True, 7.0, [-0.3, 0.2]), (0.05, True, 7.0, [-1.0, 0.2]), (0.05, True, 0.5, [-0.3, 0.2]),
                                        (0.05, True, 7.0, None), (0.05, False, 7.0, [-0.3, 0.2])):
      assert NidecTapRelease().update(brake, braking, v_ego, plan) == brake

  @staticmethod
  def tap(go, car_gas=0.0, available=True, v=7.0):
    """(PCM_SPEED lead, PCM_GAS, brake) per frame from the end of a 1 s brake on, the plan then asking for go."""
    controller = make_controller()
    CS = FakeCS()
    CS.out.vEgo = CS.out.vEgoRaw = v
    CS.car_gas, CS.car_gas_available = car_gas, available
    out, brake = [], 0
    for i in range(400):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = -0.5 if i < 100 else go
      CC.actuators.longControlState = LongCtrlState.pid
      pcm_speed, pcm_gas, brake_cmd = controller.update(CC, CS, i, i % 2 == 0)
      if brake_cmd is not None:
        brake = brake_cmd[0]
      if i >= 100:
        out.append((pcm_speed - v, pcm_gas, brake))
    return out

  def test_the_throttle_is_opened_quickly_after_a_tap(self):
    out = self.tap(0.4)
    kick = [i for i, (lead, _, _) in enumerate(out) if lead >= NIDEC_REOPEN_LEAD - 0.01]
    assert kick and kick[-1] - kick[0] <= NIDEC_REOPEN_S / DT_CTRL
    assert all(brake == 0 for _, _, brake in out[kick[0]:])
    assert all(brake == 0 or gas == 0 for _, gas, brake in out)
    assert out[-1][0] < 2.5

  def test_no_quick_opening_without_need(self):
    for args in ((0.0,), (0.4, 60.0), (0.4, 0.0, False)):  # nothing to pull for, already open, no throttle reading
      assert max(lead for lead, _, _ in self.tap(*args)) < NIDEC_REOPEN_LEAD - 0.5, args

  def test_quick_opening_ends_with_the_throttle_open(self):
    need = nidec_throttle_needed(0.5, 10.0)
    assert 30 < need < 50
    reopen = NidecReopen(DT_CTRL)
    assert not reopen.update(0.5, 10.0, 0.0)
    reopen.start()
    assert reopen.update(0.5, 10.0, 0.0)
    assert not reopen.update(0.5, 10.0, need)
    assert not reopen.update(0.5, 10.0, 0.0)  # once per release

  def test_waiting_for_the_throttle_after_a_tap_does_not_wind_up(self):
    def integral_after_tap(pitch):
      """The gas integral per frame from the end of a 1 s brake on, for a car that doesn't answer the gas."""
      controller = make_controller()
      CS = FakeCS()
      CS.out.vEgo = CS.out.vEgoRaw = 7.0
      out = []
      for i in range(500):
        CC = structs.CarControl.new_message()
        CC.enabled = CC.longActive = True
        CC.orientationNED = [0.0, pitch, 0.0]
        CC.actuators.accel = -0.5 if i < 100 else 0.4
        CC.actuators.longControlState = LongCtrlState.pid
        CS.out.aEgo = -0.5 if i < 100 else 0.0
        controller.update(CC, CS, i, i % 2 == 0)
        if i >= 100 and controller.apply_brake_last == 0:
          out.append(float(controller.nidec_pid.i))
      return out

    asked = round(NIDEC_GAS_PID_REF_DELAY_S / DT_CTRL) + 10  # from here on the car is compared with the 0.4
    flat, downhill = integral_after_tap(0.0), integral_after_tap(-0.03)
    assert flat[NIDEC_TAP_HOLD_TICKS - 10] <= flat[asked]
    assert flat[-1] > flat[asked] + 0.1  # a car that still doesn't answer gets its correction
    assert downhill[NIDEC_TAP_HOLD_TICKS - 10] > downhill[asked] + 0.05  # held there, the brake would come back

  @staticmethod
  def brake_and_release(plan, a_ego, frames=700, v_ego=12.0):
    """(applied brake, integral, request) per frame; plan and a_ego are functions of the frame."""
    controller = make_controller()
    CS = FakeCS()
    CS.out.vEgo = CS.out.vEgoRaw = v_ego
    out = []
    for i in range(frames):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = plan(i)
      CC.actuators.longControlState = LongCtrlState.pid
      CS.out.aEgo = a_ego(i)
      controller.update(CC, CS, i, i % 2 == 0)
      out.append((controller.apply_brake_last, float(controller.nidec_pid.i), controller.accel))
    return out

  def test_a_brake_command_is_not_taken_for_a_late_gas_command(self):
    # the brake answered at once and is off, the car coasts below a plan of 0 until the gas answers. The gas delay ago
    # openpilot asked for -1.5, but that was the brake: the car is not braking too little now
    out = self.brake_and_release(lambda i: -1.5 if i < 300 else 0.0, lambda i: -1.5 if i < 330 else -0.3)
    assert out[290][0] > 0
    after = [x for x in out[330:] if x[0] == 0]
    assert len(after) == len(out[330:])  # and it stays off
    assert min(i for _, i, _ in after) > -0.02

  def test_what_a_weak_brake_needed_is_not_left_to_the_gas(self):
    out = self.brake_and_release(lambda i: -1.5 if i < 300 else 0.0, lambda i: -1.4 if i < 330 else -0.3)
    assert out[290][1] < -0.1
    released = next(k for k in range(300, len(out)) if out[k][0] == 0)
    assert min(i for _, i, _ in out[released + 1:]) > -0.02

  def test_brakes_that_bite_too_hard_are_eased_off(self):
    exact, hard = (self.brake_and_release(lambda i: -2.5, lambda i, a=a: a, frames=500) for a in (-2.5, -3.5))
    assert hard[-1][0] < 0.75 * exact[-1][0]
    assert hard[-1][2] <= -2.5 * (1 - NIDEC_BRAKE_EASE_SHARE) + 1e-6  # but only so far
    # and the gas side gets none of it
    after = self.brake_and_release(lambda i: -2.5 if i < 300 else 0.0, lambda i: -3.5 if i < 310 else -0.3)
    assert after[290][1] > 0.5
    assert max(i for _, i, _ in after[360:]) <= NIDEC_PID_POS_LIMIT

  def test_the_brake_is_not_eased_right_before_the_stop(self):
    for v_ego, eased in ((1.5, False), (8.0, True)):
      out = self.brake_and_release(lambda i: -2.5, lambda i: -3.5, frames=500, v_ego=v_ego)
      assert (max(i for _, i, _ in out) > NIDEC_PID_POS_LIMIT + 1e-6) == eased

  def test_brake_that_was_eased_is_not_pressed_again_before_the_stop(self):
    controller = make_controller()
    CS = FakeCS()
    brake = []
    for i in range(500):
      v_ego = max(9.0 - 0.02 * i, 1.0)
      CS.out.vEgo = CS.out.vEgoRaw = v_ego
      # 30% too strong until the integral has eased it, then as asked
      CS.out.aEgo = -2.6 if controller.nidec_pid.i < 0.6 else -2.0
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = -2.0
      CC.actuators.longControlState = LongCtrlState.pid
      controller.update(CC, CS, i, i % 2 == 0)
      if v_ego < 4.2:
        brake.append(controller.accel)
    assert max(brake) > -2.0 + 3 * NIDEC_PID_POS_LIMIT - 0.1  # it was eased
    assert min(brake) > brake[0] - 0.05

  def test_gas_that_can_not_have_answered_yet_does_not_wind_up(self):
    # off the brake into a plan that speeds up: the gas needs its second, the car just rolls until then
    out = self.brake_and_release(lambda i: -1.0 if i < 300 else 1.0, lambda i: -1.0 if i < 330 else 0.0)
    released = next(k for k in range(300, len(out)) if out[k][0] == 0)
    assert max(i for _, i, _ in out[released:released + int(0.9 * NIDEC_GAS_PID_REF_DELAY_S / DT_CTRL)]) < 0.05

  def test_the_gas_backs_off_whenever_the_car_pulls_too_hard(self):
    controller = make_controller()
    assert controller._overshoot(0.9, 0.4) > 0.0
    assert controller._overshoot(0.4, 0.4) == controller._overshoot(-0.2, -0.5) == 0.0
    controller.apply_brake_last = 10
    assert controller._overshoot(0.9, 0.4) == 0.0

  def test_rolling_back_does_not_take_the_launch_gas_away(self):
    # wheel speeds have no sign: standing, rolling back, through zero, moving off
    back = [gas for _, gas in self.launch(1.2, [0.0] * 50 + [0.5] * 50 + [0.0] * 30 + [0.5] * 50, a_ego=1.2)]
    assert back == [gas for _, gas in self.launch(1.2, [0.0] * 50 + [0.5] * 130, a_ego=1.2)]
    assert min(back) > 110

  @staticmethod
  def launch(accel, speeds, plan=None, a_ego=0.0):
    """Pull away from a stop with the car at the given speeds. Returns (PCM_SPEED lead, PCM_GAS) per tick."""
    controller = make_controller()
    controller.plan_sm = None  # the plan is set by hand
    controller.plan_accels = None if plan is None else [plan] * 17
    CS = FakeCS()
    out = []
    for i, v in enumerate(speeds):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = accel
      CC.actuators.longControlState = LongCtrlState.pid
      CS.out.vEgo = CS.out.vEgoRaw = v
      CS.out.aEgo = a_ego if v > 0.1 else 0.0
      pcm_speed, pcm_gas, _ = controller.update(CC, CS, i, i % 2 == 0)
      out.append((pcm_speed - v, pcm_gas))
    assert controller.launch_active
    return out

  def test_the_launch_asks_for_what_the_plan_wants(self):
    waiting = [0.0] * NIDEC_BREAK_WAIT_TICKS
    leads = [self.launch(accel, waiting)[-1][0] for accel in (0.3, 0.6, 1.2)]
    assert leads[0] < leads[1] < leads[2]
    # near 1 / the servo's gain per m/s2, where it used to be 6 m/s for every plan
    assert all(2.0 < lead / accel < 4.5 for lead, accel in zip(leads, (0.3, 0.6, 1.2), strict=True))

  def test_the_launch_never_asks_for_full_speed(self):
    assert max(lead for lead, _ in self.launch(1.5, [0.0] * 60 + [0.5] * 60)) < 15.0

  def test_the_launch_kick_is_over_before_the_car_answers(self):
    leads = [lead for lead, _ in self.launch(0.8, [0.0] * NIDEC_BREAK_WAIT_TICKS)]
    assert leads[NIDEC_LAUNCH_KICK_TICKS // 2] > 1.5 * leads[-1]
    assert max(leads[NIDEC_LAUNCH_KICK_TICKS + 5:]) < 1.01 * leads[-1]

  def test_the_breakaway_lead_is_only_for_a_car_that_stays_put(self):
    stuck = [lead for lead, _ in self.launch(0.8, [0.0] * 280)]
    assert stuck[NIDEC_BREAK_WAIT_TICKS - 10] < 3.0 < 5.5 < stuck[-1]
    moved = [lead for lead, _ in self.launch(0.8, [0.0] * 100 + [0.5] * 180)]
    assert moved[-1] < 3.0

  def test_waiting_for_the_car_does_not_grow_the_launch(self):
    # actuators.accel above the plan is the plan correcting for a car that has not moved yet
    waiting = [0.0] * 100
    assert self.launch(1.5, waiting, plan=0.8)[-1] == self.launch(0.8, waiting, plan=0.8)[-1]
    assert self.launch(1.5, waiting)[-1][0] > self.launch(0.8, waiting)[-1][0]  # no live plan: as asked
    assert self.launch(0.5, waiting, plan=0.8)[-1] == self.launch(0.5, waiting)[-1]  # never raised

  def test_the_launch_backs_off_when_the_car_pulls_too_hard(self):
    speeds = [0.0] * 100 + [0.5] * 100
    asked, hard = (self.launch(0.8, speeds, a_ego=a) for a in (0.8, 1.6))
    assert hard[110] == asked[110]  # aEgo is not believed right after the first motion
    assert hard[-1][0] < 0.8 * asked[-1][0]
    assert hard[-1][0] > 0.0

  def launch_gas(self, car, speeds, accel=2.0, pitch=0.0):
    CP = CarInterface.get_non_essential_params(car)
    controller = NidecLongController(CP, CarControllerParams(CP))
    CS = FakeCS()
    gas = []
    for i, v in enumerate([0.0] * 50 + speeds):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = accel if i >= 50 else -1.0
      CC.actuators.longControlState = LongCtrlState.pid if i >= 50 else LongCtrlState.stopping
      CC.orientationNED = [0.0, pitch, 0.0]
      CS.out.vEgo = CS.out.vEgoRaw = v
      CS.out.aEgo = accel if v > 0.1 else 0.0
      gas.append(controller.update(CC, CS, i, i % 2 == 0)[1])
    return gas[50:], controller

  def test_the_civic_gets_a_burst_and_a_dip_before_the_rest_of_the_gas(self):
    (burst, burst_end), (dip, dip_end), _ = NIDEC_LAUNCH_GAS_TOP[CAR.HONDA_CIVIC]
    speeds = [0.0] * 80 + [i * 0.02 for i in range(400)]
    gas, controller = self.launch_gas(CAR.HONDA_CIVIC, speeds)
    off = next(i for i, g in enumerate(gas) if g > 0)  # the brake is off
    burst_end, dip_end = (off + round(t * 100) for t in (burst_end, dip_end))
    assert set(gas[off:burst_end - 1]) == {burst}
    assert max(gas[burst_end + 1:dip_end - 1]) <= dip
    assert min(gas[burst_end + 1:dip_end - 1]) >= 100  # less is no torque to the PCM
    assert min(gas[dip_end + 15:]) > 190
    assert not controller.launch_rolling_off
    # a downhill start is out of the launch window (1.5 m/s) before the dip is over
    fast = self.launch_gas(CAR.HONDA_CIVIC, [0.0] * 30 + [min(i * 0.05, 2.5) for i in range(200)])[0]
    assert max(fast[burst_end + 1:dip_end - 1]) <= dip < fast[dip_end + 20]
    # other cars keep what they had
    assert max(g for g, v in zip(self.launch_gas(CAR.HONDA_PILOT, speeds)[0], speeds, strict=True) if v < 1.0) == 198

  def test_the_burst_is_for_the_plan_two_seconds_ahead(self):
    plan = [0.2 + 1.8 * min(t / 2.0, 1.0) for t in PLAN_T_IDXS]
    controller = make_controller()
    assert controller._launch_gas(0.2, 0.0) < 120
    controller.plan_accels = plan
    assert controller._launch_gas(0.2, 0.0) > 190
    controller.launch_gas_ticks = 100
    assert controller._launch_gas(0.2, 0.0) < 120
    controller.launch_gas_ticks = 0
    controller.plan_accels = [0.3] * len(plan)  # a gentle start has none
    assert controller._launch_gas(0.2, 0.0) < 120

  def test_the_civic_gets_more_launch_gas_uphill_or_when_stuck(self):
    waiting = [0.0] * 100
    assert self.launch_gas(CAR.HONDA_CIVIC, waiting, pitch=0.05)[0][-1] > self.launch_gas(CAR.HONDA_CIVIC, waiting)[0][-1] + 10
    assert self.launch_gas(CAR.HONDA_CIVIC, waiting, pitch=-0.05)[0][-1] == self.launch_gas(CAR.HONDA_CIVIC, waiting)[0][-1]
    assert self.launch_gas(CAR.HONDA_CIVIC, [0.0] * 280)[0][-1] == 198

  def test_the_launch_limit_ends_with_the_brake_or_the_driver(self):
    controller = self.launch_gas(CAR.HONDA_CIVIC, [0.0] * 80 + [2.0] * 50)[1]
    assert controller.launch_rolling_off
    drive(controller, [(1.0, -2.0, LongCtrlState.pid)])
    assert not controller.launch_rolling_off

  def test_a_plan_the_car_can_not_follow_teaches_nothing(self):
    def learn(accel, a_ego):
      controller = make_controller()
      CS = FakeCS()
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = accel
      CC.actuators.longControlState = LongCtrlState.pid
      CS.out.vEgo = CS.out.vEgoRaw = 12.0
      CS.out.aEgo = a_ego
      CS.car_gas = 40.0
      for i in range(1500):
        controller.update(CC, CS, i, i % 2 == 0)
      return controller.learned_values()
    before, beyond, within = make_controller().learned_values(), learn(2.0, 1.1), learn(0.5, 0.3)
    for key in ("speed_factor", "speed_alpha", "gas_factor"):
      assert beyond[key] == before[key], key
    assert beyond["wind_factor"] <= before["wind_factor"]
    assert within["speed_alpha"]["25"] > before["speed_alpha"]["25"]
    # a car that does more than it was asked to still teaches
    assert learn(1.2, 2.0)["speed_factor"] != before["speed_factor"]

  def test_the_gas_lead_stays_moderate(self):
    controller = make_controller()
    controller.average_factor = 0.02
    drive(controller, STOP_AND_GO)
    assert controller.average_factor >= NIDEC_AVERAGE_FACTOR_MIN

  def test_full_controller_engaged_outputs_are_capnp_types(self):
    # actuatorsOutput is a capnp builder: numpy floats from the controller crash card on the first engaged frame
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CI = CarInterface(CP)
    CS: Any = CI.CS
    CS.out = structs.CarState.new_message()
    CS.out.vEgo = CS.out.vEgoRaw = 10.0
    CS.out.cruiseState.speed = 30.0
    CS.is_metric, CS.v_cruise_factor = False, 0.44704
    CS.acc_hud, CS.lkas_hud, CS.stock_brake = defaultdict(int), defaultdict(int), defaultdict(int)
    for i in range(50):
      CC = structs.CarControl.new_message()
      CC.enabled = CC.longActive = True
      CC.actuators.accel = -1.5 if i < 25 else 1.0
      CC.actuators.longControlState = LongCtrlState.pid
      CI.apply(CC.as_reader(), i * 10_000_000)

  def test_learned_values_round_trip(self):
    controller = make_controller()
    drive(controller, STOP_AND_GO)
    learned = controller.learned_values()
    store = LearnedStore()
    store.data = {"version": LEARNED_VERSION, **json.loads(json.dumps(learned))}
    for key, bands in (("gas_factor", NIDEC_GAS_BANDS), ("speed_factor", NIDEC_SPEED_BANDS),
                       ("brake_gain", NIDEC_BRAKE_BANDS), ("brake_coast", NIDEC_BRAKE_BANDS)):
      assert store.get_bands(key, bands, lambda band, speed: -1.0) == learned[key]
    assert store.get("sat_accel", -1.0) == learned["sat_accel"]
    # another version, or nothing stored, starts from the defaults
    store.data = {}
    assert store.get("sat_accel", 0.9) == 0.9
    # version 1 starts over with what it could learn wrong and keeps the rest
    old = {**json.loads(json.dumps(learned)), "version": 1}
    new = migrate(old)
    assert new["version"] == LEARNED_VERSION
    assert set(old) - set(new) == set(LEARNED_WRONG_IN_V1)
    assert new["brake_gain"] == old["brake_gain"]
    assert migrate(new) == new
    for junk in (None, [], "x", {}, {"version": 99}):
      assert migrate(junk) == {}
    # NaN and infinity get through JSON
    store.data = {"version": LEARNED_VERSION, **json.loads('{"sat_accel": NaN}')}
    for bad in (math.nan, math.inf, -math.inf, None, "1"):
      store.data["gas_factor"] = {band: bad for band, _ in NIDEC_GAS_BANDS}
      assert set(store.get_bands("gas_factor", NIDEC_GAS_BANDS, lambda band, speed: 1.0).values()) == {1.0}
    assert store.get("sat_accel", 0.9) == 0.9
