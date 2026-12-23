import json
import math
from collections import defaultdict

from opendbc.car import DT_CTRL, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.nidec_long import LEARNED_VERSION, NIDEC_GAS_BANDS, NIDEC_SPEED_BANDS, LearnedStore, NidecLongController
from opendbc.car.honda.nidec_long_helpers import NIDEC_BRAKE_BANDS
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


def make_controller():
  CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
  return NidecLongController(CP, CarControllerParams(CP))


STOP_AND_GO = [
  (5.0, 0.5, LongCtrlState.pid),
  (8.0, -2.0, LongCtrlState.pid),
  (3.0, -1.0, LongCtrlState.stopping),
  (4.0, 1.0, LongCtrlState.pid),
]


class TestNidecLong:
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
    class PlanSM:
      def __init__(self, accels):
        self.alive, self.updated = {'longitudinalPlan': True}, {'longitudinalPlan': True}
        self.msg = type("P", (), {"accels": accels})()

      def update(self, timeout=0):
        pass

      def __getitem__(self, k):
        return self.msg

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

  def test_full_controller_engaged_outputs_are_capnp_types(self):
    # actuatorsOutput is a capnp builder: numpy floats from the controller crash card on the first engaged frame
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CI = CarInterface(CP)
    CS = CI.CS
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
