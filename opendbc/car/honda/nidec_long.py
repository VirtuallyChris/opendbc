"""Honda Nidec longitudinal control with on-car learners.

Ported from mvl-boston/opendbc mdx-pedaltest (a446f930b), the Nidec gas and brake work merged in his PRs
#639-#858: the speed-lead model for PCM_SPEED, the multi-band gas and speed learners, the speed-channel
ceiling, the PCM_GAS feedforward with its smoothing learner, the launch governor, gas recovery windows
and the override pedal mirror, the release gas boost, the delayed-plan integral (nidec_pid), and the
speed-banded brake gain and coast decel with the brake floor, stopping hold and low-speed guards.
The logic and constants are his; this file only collects them out of the car controller.
Left out: hybrid/EV launch handling, Bosch, lateral and HUD work, and the brake release ramp after
disengage (it needs a panda safety change; the 32/frame ramp applies only while longitudinal is active).

Why: a Nidec PCM is not commanded an acceleration. openpilot sends ACC_HUD with a target speed
(PCM_SPEED) and a gas cap (PCM_GAS), and the PCM's own speed servo decides the throttle. Upstream maps
the plan to PCM_SPEED = vEgo + a fixed lead, so the car lags and doesn't follow the plan. Here the lead
and the gas cap are learned per speed band from how the car answers, and the brake is learned the same way.

Learned values persist in the JSON param HondaNidecLongLearned, written once a minute.
"""
import math
from collections import deque
from typing import TypeGuard

import numpy as np

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL, rate_limit, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.common.pid import PIDController
from opendbc.car.honda.nidec_pedal import PEDAL_DELAY_S, NidecPedal, pedal_coast
from opendbc.car.honda.values import CAR, HondaFlags
from opendbc.car.honda.nidec_long_helpers import DelayLine, NIDEC_BRAKE_ACCEL_SCALE, NIDEC_BRAKE_BANDS, NidecAccelValid, \
                                                NIDEC_LAUNCH_GAS_FULL_ACCEL, NidecBrakeCoast, NidecBrakeGain, \
                                                nidec_band_weights as band_weights, \
                                                nidec_brake_coast_error, nidec_brake_floor, nidec_brake_gain_error, \
                                                nidec_brake_guard, nidec_brake_low_speed, nidec_brake_no_release, \
                                                nidec_brake_scale, nidec_launch_gas, nidec_plan_boost_trigger, nidec_set_speed_governed, \
                                                nidec_speed_channel_pinned, nidec_speed_lead_mps, nidec_stopping_brake, \
                                                nidec_stopping_hold, nidec_uphill_hold, NidecSoftStop, NIDEC_WHEEL_SPEED_MIN, \
                                                NidecBrakeShaper, NIDEC_BRAKE_SHAPE_DELAY, NidecTapRelease, \
                                                NIDEC_TAP_DOWNHILL, NidecReopen, NIDEC_REOPEN_LEAD, NIDEC_REOPEN_GAS

try:
  from openpilot.common.params import Params
except ImportError:
  Params = None
try:
  import openpilot.cereal.messaging as messaging
except ImportError:
  messaging = None

LongCtrlState = structs.CarControl.Actuators.LongControlState

LEARNED_PARAM = "HondaNidecLongLearned"
LEARNED_VERSION = 2
# Version 1 could learn these from a launch surge and from plans the car can't follow (see NIDEC_SAT_ACCEL_MIN and the
# ceiling learner): start over with them, once, and keep the rest
LEARNED_WRONG_IN_V1 = ("average_factor", "wind_factor", "sat_accel", "speed_factor", "speed_alpha")
SAVE_PERIOD_FRAMES = 6000  # 60 s

# Multi-band gas/speed channels: piecewise-linear interpolation across these nodes (m/s). The gas channel
# has nodes at 0/10/20/30 mph and the speed channel at 5/15/25/35 mph, offset so the two channels don't
# equilibrate on the same frames; "low" (10 m/s) and "high" (16 m/s) are the original two bands.
NIDEC_GAS_BANDS = (
  ("00", 0.0),
  ("10", 10.0 * CV.MPH_TO_MS),
  ("20", 20.0 * CV.MPH_TO_MS),
  ("low", 10.0),
  ("30", 30.0 * CV.MPH_TO_MS),
  ("high", 16.0),
)
# 55/75 mph nodes added to the upstream speed bands: the Civic's speed servo keeps weakening past 16 m/s (dv gain
# 0.19 at 14-22 m/s, 0.13 at 22-40), which a single edge node at 16 m/s can't follow. On other cars they seed from
# the 16 m/s node, so nothing changes until they learn.
NIDEC_SPEED_BANDS = (
  ("05", 5.0 * CV.MPH_TO_MS),
  ("15", 15.0 * CV.MPH_TO_MS),
  ("low", 10.0),
  ("25", 25.0 * CV.MPH_TO_MS),
  ("35", 35.0 * CV.MPH_TO_MS),
  ("high", 16.0),
  ("55", 55.0 * CV.MPH_TO_MS),
  ("75", 75.0 * CV.MPH_TO_MS),
)

# Speed-channel learner backstops: plant-plausibility bounds, not tuning. The speed factor is m/s of
# PCM_SPEED lead per m/s2 of requested accel (MDX servo 2.2-3.0). Above 16 the integral loop through
# nidec_pid goes unstable behind the ~0.9 s servo dead time (CR-V 2015 limit-cycled at 23-43).
NIDEC_SPEED_FACTOR_DEFAULT = 4.0
NIDEC_SPEED_FACTOR_MIN = 1.0
NIDEC_SPEED_FACTOR_MAX = 16.0
# zero-accel servo offset, m/s
NIDEC_SPEED_ALPHA_MAX = 1.5
# speed-channel ceiling, m/s2; every Nidec PCM sustains at least NIDEC_SAT_ACCEL_MIN on its speed
# channel, so a lower value is a collapsed learner, not a measurement
NIDEC_SAT_ACCEL_DEFAULT = 0.9
NIDEC_SAT_ACCEL_MIN = 0.3
# (m/s, m/s2): plans up to here the Civic follows. With the full wire and a lead past 6 m/s it held 1.26 at 3-8 m/s, 1.15 at
# 8-13 and 0.92 at 13-20, and a plan of 1.0 got 0.87 on average (26 min of real driving). A shortfall against a plan above
# this says nothing about the gains, so the learners sit it out.
NIDEC_FOLLOWS_ACCEL = {CAR.HONDA_CIVIC: ([11., 17.], [1.0, 0.8])}
# The gas is led by 1/average_factor. The Civic's pedal follows slowly enough to teach 0.03, and a lead of 1/0.03 threw the
# command between nothing and everything with a steady plan (35% of the time instead of 3%), which the car doesn't follow
NIDEC_AVERAGE_FACTOR_MIN = 0.25
# knee bounds, m/s of lead: below DV_SAT_MIN the servo is never treated as saturated (stock launches
# with a 2.8 m/s lead); beyond DV_SAT_MAX surplus lead provably does nothing and is bled
NIDEC_DV_SAT_MIN = 2.5
NIDEC_DV_SAT_MAX = 10.0
# the speed-channel learners compare aEgo with the command the servo is answering now, sent ~0.9 s ago (MDX)
NIDEC_SERVO_LAG_FRAMES = 90
# one-pole filter on aEgo for the ceiling gates, ~0.2 s
NIDEC_AEGO_FILTER_ALPHA = 0.05
# 2 s at 100 Hz: gas-channel recovery window after the wire comes out of a dead state
GAS_RECOVERY_TICKS = 200
# after a brake release while rolling the car can't answer yet: the integral may not wind up on that (100 Hz ticks)
NIDEC_TAP_HOLD_TICKS = 200

# Gas-side plan lookahead. The PCM answers PCM_SPEED/PCM_GAS ~1 s late (Civic: 1.0-1.4 s from real drives), while
# actuators.accel is the plan only CP.longitudinalActuatorDelay ahead (sized for the brake, which answers in 0.24 s).
# The gas side adds the planned change between those two times, from longitudinalPlan.accels, so the servo is asked
# now for what the plan wants when it answers. Bounded, and zero without a live plan.
# longitudinalPlan.accels time grid: ModelConstants.T_IDXS[:CONTROL_N]
PLAN_T_IDXS = [10.0 * (i / 32) ** 2 for i in range(17)]
NIDEC_GAS_LOOKAHEAD_S = 1.2
NIDEC_GAS_LOOKAHEAD_MAX = 1.0  # m/s2
# Gas-side integral. nidec_pid compared aEgo with the plan now, but the car is answering the command sent ~1 s ago, so
# after every pull-away it integrated an error the car was about to fix, swung the gas back, and the car surged on a
# ~5 s cycle. The gas side compares with the gas command (plan + lookahead) from NIDEC_GAS_PID_REF_DELAY_S ago, at
# NIDEC_GAS_PID_SCALE of the gain. Civic sim, nine cars from quick to slow to answer: accel off the plan 0.26 -> 0.21
# m/s2, on a hill half. It also holds with a plan that sees 0.4 s ahead and with a noisy one, where a longer lookahead
# starts to cost speed tracking.
NIDEC_GAS_PID_REF_DELAY_S = 1.2
NIDEC_GAS_PID_SCALE = 0.35
# The brake answers at once, so nothing the gas side knows about its delay may reach it, and the other way around:
#   a command sent with the brake on was answered long ago. Until the gas commands since the release are the ones being
#   answered, the integral compares with the plan a brake delay ago. With the gas delay it still saw the brake command,
#   took the coasting car for one that didn't slow enough and kept the gas shut (Civic sim: 0.7 m/s under the plan).
#   No more than coasting though: gas for a plan that speeds up isn't there yet, and waiting for it wound up launches;
#   what the integral added to a weak brake is dropped at the release, it says nothing about the gas;
#   brakes that bite harder than the learners expect are eased by up to this share of the request. The learners only add
#   brake (NIDEC_BRAKE_GAIN_MIN), and with the gas side's 0.2 m/s2 limit the car stopped at 3.4 m/s2 for a plan of 2.5.
#   Nothing is eased anew right before the stop: that comes back as a firmer last moment (1.0 -> 1.5 m/s2 on a 15% grade).
#   What is eased by then stays: taking it back pressed the brake a second time at 4 m/s (0.94 -> 1.24 m/s2).
NIDEC_BRAKE_EASE_SHARE = 0.35
NIDEC_BRAKE_EASE_BP = [2., 4.]  # m/s
NIDEC_PID_POS_LIMIT = 0.2  # m/s2, the most the integral adds to the plan otherwise

# Launch. The PCM answers ~1 s late, so nothing sent while the car is still standing can be corrected by watching the
# car: a fixed 6 m/s breakaway lead, full gas and a plan that grows because the car hasn't moved yet all arrived at once,
# and a 0.8 m/s2 plan got 1.5. So the launch asks for what the plan wants and no more:
#   lead for the planned accel, times a scale learned from how the car answered its earlier launches;
#   a kick right after the brake release, short enough that it only shortens the wait;
#   the breakaway lead only for a car that still stands NIDEC_BREAK_WAIT_TICKS after the release (a hill), ramped in;
#   less lead as soon as the car pulls harder than it was asked to NIDEC_GAS_PID_REF_DELAY_S ago. Never the brake:
#   gas is zero with any brake, and the PCM would start its delay over.
NIDEC_LAUNCH_KICK = 1.8
NIDEC_LAUNCH_KICK_TICKS = 30
NIDEC_BREAK_WAIT_TICKS = 120
NIDEC_BREAK_RAMP_TICKS = 100
NIDEC_OVER_KP = 0.5
NIDEC_LAUNCH_BLIND_TICKS = 30  # after the first motion aEgo is the speed filter answering a wheel speed sensor edge
NIDEC_LAUNCH_LEARN = 0.2  # scale change per launch for each m/s2 of error
NIDEC_LAUNCH_SCALE_MIN = 0.5
NIDEC_LAUNCH_SCALE_MAX = 2.0
# The Civic's PCM winds up while the car still stands, and the turbo and the torque converter deliver it all at once: with
# the full wire a 2.0 m/s2 plan got 3.0 one second after the first motion, then 1.3 (9 launches). PCM_SPEED makes no
# difference to that, and more gas before the car rolls only delays the surge (3 launches with 108, then 198: 2.5-2.8).
# So these cars get a burst that starts the engine pulling, a dip before the PCM has wound up, and the rest after it:
# ((PCM_GAS, until s after the brake release), ...) for a plan of NIDEC_LAUNCH_GAS_ACCEL, less for a gentler one, more
# uphill, until the car rolls. On a model fitted to those 12 launches it is quicker than any constant gas with that peak.
NIDEC_LAUNCH_GAS_TOP = {CAR.HONDA_CIVIC: ((198.0, 0.6), (120.0, 1.3), (198.0, float("inf")))}
NIDEC_LAUNCH_GAS_ACCEL = 2.0  # m/s2
NIDEC_LAUNCH_BURST_LOOKAHEAD_S = 2.0
NIDEC_LAUNCH_GAS_PER_HILL = 30.0  # PCM_GAS per m/s2 of grade: gentle starts uphill as quick as before (3 to 15%)
NIDEC_LAUNCH_ROLL_BP = [3., 5.]  # m/s, from the launch gas to as much as the plan wants

# comma pedal (nidec_pedal.py): the car answers it twice as fast as the PCM's cruise control, so the integral may do more
FORWARD_GEARS = (structs.CarState.GearShifter.drive, structs.CarState.GearShifter.sport, structs.CarState.GearShifter.low)
NIDEC_PEDAL_PID_SCALE = 0.5
NIDEC_PEDAL_PID_LIMIT = 0.5  # m/s2
NIDEC_PEDAL_COAST_SPEED = 3.0  # m/s, slower it creeps
NIDEC_PEDAL_COAST_HYST = 0.05  # m/s2

DEFAULTS = {
  "average_factor": 0.5,   # PCM one-pole smoothing of PCM_GAS, as modeled by the feedforward
  "car_gas_scale": 0.3,    # applied pedal (CAR_GAS) per PCM_GAS
  "creep_factor": 1.0,
  "wind_factor": 1.0,
  "sat_accel": NIDEC_SAT_ACCEL_DEFAULT,
  "launch_scale": 1.0,     # launch lead over the lead the speed channel would send
  "launch_gas": 110.0,     # PCM_GAS; stock 104-114
  "launch_dv_break": 6.0,  # m/s, breakaway lead until first motion
  "brake_gain_seed": 0.4,  # upstream's single brake gain
}
# below ~100 the PCM treats PCM_GAS as no torque (route 250: gas 1-99 gave the same +0.02 m/s2 as 0)
LAUNCH_GAS_MIN = 100.0


def _max_accel(v):
  # CarControllerParams.NIDEC_MAX_ACCEL_BP/V, which normalizes the gas target
  return float(np.interp(v, [0.0, 4.0, 10., 20.], [0.5, 2.4, 1.4, 0.6]))


# Per-car starting points for the learners, measured from public commaCarSegments drives of the car with upstream
# openpilot longitudinal (PCM_SPEED/PCM_GAS/COMPUTER_BRAKE from the panda tx echo vs the car's response). Without them
# every car starts from the MDX-derived defaults above and spends its first drives learning toward its own values.
#
# HONDA_CIVIC (2016-18, Nidec), 18 segments / 14 min engaged from 13 cars:
#   speed servo: dead time + lag ~1.1 s; dv gain 0.33 (m/s2)/(m/s) to 11 m/s, 0.19 at 18, 0.13 at 30. Speed factor
#     (lead per m/s2) is its inverse. (The learners' 0.9 s lag was kept: 1.1 s made no difference in the sim.)
#   PCM_GAS: with a positive lead, gas 1-50 gave +0.06 m/s2, 50-100 +0.29, 100+ +0.5; about 45% of upstream's engaged
#     gas frames sat under 50. Seeded so the wire is ~25 + 90 * accel: gas alpha carries the 25, gas factor the slope
#     (both through the 1/1.44/NIDEC_MAX_ACCEL_V normalization of the gas target).
#   coast decel (no gas, no brake): 0.29 m/s2 at 5-10 m/s, 0.37 at 10-15, 0.21 at 15-20, 0.09 at 20-30, 0.06 above.
#   brake: 0.24 s to answer; delivered per nominal m/s2 1.19 below 5 m/s, 0.99 at 5-10, 0.91 at 10-15, 0.75 at
#     15-20, 0.55 above 30. Brake gain factor = 1 / effectiveness - 1 (gain never below 1).
def _civic_coast(v):
  return float(np.interp(v, [0.0, 2.0, 7.5, 12.5, 17.5, 25.0, 35.0], [0.0, 0.1, 0.29, 0.37, 0.21, 0.09, 0.06]))


def _civic_brake_eff(v):
  return float(np.interp(v, [2.5, 7.5, 12.5, 17.5, 25.0, 32.5], [1.19, 0.99, 0.91, 0.75, 0.90, 0.55]))


def _civic_servo_gain(v):
  return float(np.interp(v, [5.0, 11.0, 18.0, 30.0], [0.33, 0.33, 0.19, 0.13]))


NIDEC_CAR_SEEDS = {
  CAR.HONDA_CIVIC: {
    # city bands only: seeding the highway bands from the weak highway gain (factor ~7.7) tracked worse after learning
    # than starting them at the default (sim on the identified plant), so they learn from 4.0
    "speed_factor": lambda v: float(np.clip(1.0 / _civic_servo_gain(v), NIDEC_SPEED_FACTOR_MIN, NIDEC_SPEED_FACTOR_MAX))
                              if v <= 16.0 else NIDEC_SPEED_FACTOR_DEFAULT,
    # never below the default: the data only shows upstream's gas too low at city speeds; at highway speed the
    # NIDEC_MAX_ACCEL_V normalization already puts it near the rail
    "gas_factor": lambda v: max(90.0 * 1.44 * _max_accel(v) / 198.0, 1.0),
    "gas_alpha": lambda v: 25.0 * _max_accel(v) / 198.0,
    "brake_gain": lambda v: max(1.0 / _civic_brake_eff(v) - 1.0, 0.0),
    "brake_coast": _civic_coast,
  },
}


def compute_brake_nidec(accel, speed, creep_factor):
  """Normalized brake for an accel request, with upstream's creep brake below 2.3 m/s."""
  creep_brake = 0.0
  creep_speed = 2.3
  creep_brake_value = 0.15
  if speed < creep_speed:
    creep_brake = (creep_speed - speed) / creep_speed * creep_brake_value
  gb = float(accel) / NIDEC_BRAKE_ACCEL_SCALE - creep_brake * creep_factor
  return float(np.clip(-gb, 0.0, 1.0))


def actuator_hysteresis(brake, braking, brake_steady):
  brake_hyst_on = 0.02    # to activate brakes exceed this value
  brake_hyst_off = 0.005  # to deactivate brakes below this value
  # don't change brake command for small oscillations within this value: half a count. Upstream's 0.01 held the command
  # flat and then moved it in steps, which the ringing brake pressure (see NidecBrakeShaper) turned into jerks
  brake_hyst_gap = 0.002

  if (brake < brake_hyst_on and not braking) or brake < brake_hyst_off:
    brake = 0.
  braking = brake > 0.

  if brake == 0.:
    brake_steady = 0.
  elif brake > brake_steady + brake_hyst_gap:
    brake_steady = brake - brake_hyst_gap
  elif brake < brake_steady - brake_hyst_gap:
    brake_steady = brake + brake_hyst_gap
  return brake_steady, braking, brake_steady


def brake_pump_hysteresis(apply_brake, apply_brake_last, last_pump_ts, ts):
  pump_on = False
  # restart the pump on a brake increase, or every 20 s of steady braking to prevent pressure bleeding
  if apply_brake > apply_brake_last or (ts - last_pump_ts > 20. and apply_brake > 0):
    last_pump_ts = ts
  # once the pump is on, run it for at least 0.2s
  if ts - last_pump_ts < 0.2 and apply_brake > 0:
    pump_on = True
  return pump_on, last_pump_ts


def migrate(data):
  """Learned values as stored by any version, for this one."""
  if not isinstance(data, dict):
    return {}
  if data.get("version") == 1:
    return {**{k: v for k, v in data.items() if k not in LEARNED_WRONG_IN_V1}, "version": LEARNED_VERSION}
  return data if data.get("version") == LEARNED_VERSION else {}


class LearnedStore:
  """All learned values in one JSON param, loaded at start and saved in the background."""
  def __init__(self):
    self._params = None
    data = None
    if Params is not None:
      try:
        self._params = Params()
        data = self._params.get(LEARNED_PARAM)
      except Exception:
        self._params, data = None, None
    self.data = migrate(data)

  @staticmethod
  def _usable(value) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and math.isfinite(value)  # JSON takes NaN, the controller would crash on it

  def get(self, key, default):
    value = self.data.get(key)
    return float(value) if self._usable(value) else float(default)

  def get_bands(self, key, bands, seed):
    values = self.data.get(key)
    values = values if isinstance(values, dict) else {}
    return {band: float(values[band]) if self._usable(values.get(band)) else float(seed(band, speed))
            for band, speed in bands}

  def save(self, values):
    if self._params is not None:
      self._params.put(LEARNED_PARAM, {"version": LEARNED_VERSION, **values})  # doesn't wait for the disk


class NidecLongController:
  def __init__(self, CP, params):
    self.CP = CP
    self.params = params
    # with a comma pedal the PCM's cruise control stays off: no launch lead, no reopening and none of the gas learners
    self.pedal = NidecPedal(2 * DT_CTRL) if CP.flags & HondaFlags.NIDEC_PEDAL else None
    self.gas_lookahead_s = NIDEC_GAS_LOOKAHEAD_S if self.pedal is None else PEDAL_DELAY_S
    gas_ref_delay = NIDEC_GAS_PID_REF_DELAY_S if self.pedal is None else PEDAL_DELAY_S
    self.gas_pid_scale = NIDEC_GAS_PID_SCALE if self.pedal is None else NIDEC_PEDAL_PID_SCALE
    self.gas_pid_limit = NIDEC_PID_POS_LIMIT if self.pedal is None else NIDEC_PEDAL_PID_LIMIT
    self.store = LearnedStore()
    get = self.store.get
    seeds = NIDEC_CAR_SEEDS.get(CP.carFingerprint, {})

    self.braking = False
    self.brake_steady = 0.
    self.brake_rated = 0.  # brake request, rate limited
    self.tap_release = NidecTapRelease()
    self.reopen = NidecReopen(DT_CTRL)
    self.brake_shaper = NidecBrakeShaper(DT_CTRL)
    self.brake_last = 0.  # and shaped
    self.apply_brake_last = 0
    self.last_applied_brake = 0.0
    self.last_pump_ts = 0.
    self.accel = 0.0
    self.pitch = 0.0
    self.new_accel = 0
    self.pcm_accel = 0

    # release gas boost, armed from the planner's own accels[0]: actuators.accel is pinned at stopAccel
    # while longcontrol sits in its stopping state, so it trails the plan by up to ~1 s
    self.nidec_gas_boost = False
    self.plan_sm = messaging.SubMaster(['longitudinalPlan']) if messaging is not None else None
    self.plan_accel = 0.0
    self.plan_accel_rising = False
    self.plan_accel_negative = False
    self.plan_accels = None
    self.gas_lookahead = 0.0

    # extra accel on top of the plan from the tracking error (k_i moved here from longitudinalTuning)
    self.nidec_pid = PIDController(k_p=([0,], [0,]),
                                   k_i=([0.01, 5., 35.], [1.2, 0.8, 0.5]),
                                   k_f=1,
                                   pos_limit=NIDEC_PID_POS_LIMIT,
                                   neg_limit=self.params.NIDEC_ACCEL_MIN)
    self.nidec_pid.reset()
    self.nidec_pid_factor = 0.0
    self.brake_ease_share = 0.0

    # Both brake-side integrators read the accel the brake delivers now against the command it is
    # answering, CP.longitudinalActuatorDelay and the shaper's delay ago. plan_accel_delay runs every tick (nidec_pid),
    # brake_cmd_delay at the 50 Hz brake send (accel command, normalized brake, speed, whether a brake
    # request was up and whether the brake floor set the brake).
    brake_delay = CP.longitudinalActuatorDelay + NIDEC_BRAKE_SHAPE_DELAY
    self.plan_accel_delay = DelayLine(brake_delay, DT_CTRL)
    self.gas_ref_delay = DelayLine(gas_ref_delay, DT_CTRL)
    self.gas_ref_braked = DelayLine(gas_ref_delay, DT_CTRL, False)  # whether the brake was on back then
    self.brake_cmd_delay = DelayLine(brake_delay, 2 * DT_CTRL, (0.0, 0.0, 0.0, False, False))

    self.windfactor = get("wind_factor", DEFAULTS["wind_factor"])
    self.windfactor_before_gasmax = self.windfactor_before_brake = self.windfactor

    # speed-banded brake gain and coast decel; coast nodes seed from the wind term at their speed
    brake_gain_seed = seeds.get("brake_gain", lambda v: DEFAULTS["brake_gain_seed"])
    brake_coast_seed = seeds.get("brake_coast", lambda v: self.wind_brake(v) * NIDEC_BRAKE_ACCEL_SCALE)
    self.brake_gain = NidecBrakeGain(self.store.get_bands("brake_gain", NIDEC_BRAKE_BANDS, lambda band, speed: brake_gain_seed(speed)))
    self.brake_coast = NidecBrakeCoast(self.store.get_bands("brake_coast", NIDEC_BRAKE_BANDS, lambda band, speed: brake_coast_seed(speed)))
    self.brake_pid_factor = 0.0
    self.gas_off_time = 0.0  # s the gas wire has been at zero, counted at the 50 Hz brake send
    self.accel_valid = NidecAccelValid(DT_CTRL)
    self.soft_stop = NidecSoftStop(2 * DT_CTRL)

    # PCM_GAS feedforward: a model of the PCM's one-pole smoothing of our commands
    self.prior_gas_average = 0.0
    self.average_factor = max(NIDEC_AVERAGE_FACTOR_MIN, get("average_factor", DEFAULTS["average_factor"]))
    self.average_factor_sens = 0.0  # d(prior_gas_average)/d(average_factor)
    self.car_gas_per_pcm_gas = get("car_gas_scale", DEFAULTS["car_gas_scale"])
    self.creep_factor = get("creep_factor", DEFAULTS["creep_factor"])

    # Multi-band gas and speed channels: each node carries its own factor/alpha and learns in proportion
    # to its hat weight. One scalar per channel equilibrates on highway frames and leaves the low-speed
    # target wrong (the gas target is normalized by NIDEC_MAX_ACCEL_V, ~2x too steep for the MDX, and the
    # speed servo's gain is lower below ~30 mph).
    gas_factor_seed = seeds.get("gas_factor", lambda v: 1.0)
    gas_alpha_seed = seeds.get("gas_alpha", lambda v: 0.0)
    self.gas_factors = self.store.get_bands("gas_factor", NIDEC_GAS_BANDS, lambda band, speed: gas_factor_seed(speed))
    self.gas_alphas = self.store.get_bands("gas_alpha", NIDEC_GAS_BANDS, lambda band, speed: gas_alpha_seed(speed))
    self.gas_factors_before_gasmax = dict(self.gas_factors)
    self.gas_factors_nomaxspeed = dict(self.gas_factors)
    self.gas_alphas_nomaxspeed = dict(self.gas_alphas)
    speed_factor_seed = seeds.get("speed_factor", lambda v: NIDEC_SPEED_FACTOR_DEFAULT)
    self.speed_factors = self.store.get_bands("speed_factor", NIDEC_SPEED_BANDS, lambda band, speed: speed_factor_seed(speed))
    self.speed_alphas = self.store.get_bands("speed_alpha", NIDEC_SPEED_BANDS, lambda band, speed: 0.0)

    self.sat_accel = get("sat_accel", DEFAULTS["sat_accel"])
    self.sat_deficit_frames = self.sat_excess_frames = 0
    # (accel, wire gas pinned, speed-channel learn gate) per frame, read back a servo lag later
    self.speed_cmd_hist: deque[tuple[float, bool, bool]] = deque([(0.0, False, False)] * NIDEC_SERVO_LAG_FRAMES,
                                                                 maxlen=NIDEC_SERVO_LAG_FRAMES)
    self.a_ego_filt = 0.0

    # launch governor: owns standstill -> moving with stock-shaped commands (small dv step, immediate gas
    # seed, SET_ME_X01 power flag). The parameters learn once per launch from direct measurements and are
    # bracketed from both sides, so none can run away.
    self.launch_scale = get("launch_scale", DEFAULTS["launch_scale"])
    self.gas_launch = get("launch_gas", DEFAULTS["launch_gas"])
    if self.gas_launch < LAUNCH_GAS_MIN:
      self.gas_launch = DEFAULTS["launch_gas"]
    self.dv_break = get("launch_dv_break", DEFAULTS["launch_dv_break"])
    self.launch_active = False
    self.launch_ticks = 0
    self.launch_release_tick = -1
    self.launch_move_tick = -1
    self.launch_lurch_sum = 0.0
    self.launch_lurch_n = 0
    self.launch_err_sum = 0.0
    self.launch_err_n = 0
    self.launch_ceiling_ticks = 0
    self.launch_recovery_ticks = 0  # 2 s after a launch window: the car is still answering it
    self.launch_gas_top = NIDEC_LAUNCH_GAS_TOP.get(CP.carFingerprint)
    self.follows_accel = NIDEC_FOLLOWS_ACCEL.get(CP.carFingerprint)
    self.launch_gas_ticks = 0  # since the brake release, for launch_gas_top
    self.launch_rolling_off = False  # from the launch until the car rolls, for cars with a launch_gas_top

    # gas-channel recovery window: opened at driver-gas override release, launch window exit, openpilot
    # brake release and engage while rolling. The wire restarts from a dead state there (the gas+brake
    # guard zeroes it for the whole brake period), so the rise clip opens up and the learners pause.
    self.gas_recovery_ticks = 0
    self.tap_hold_ticks = 0
    self.gas_pressed_prev = False
    self.long_active_prev = False

  def wind_brake(self, v_ego):
    """Normalized brake the car sheds to drag at speed (not m/s2)."""
    return float(np.interp(v_ego, [0.0, 2.3, 35.0], [0.001, 0.002, 0.15]) * self.windfactor)

  def learned_values(self):
    return {
      "average_factor": self.average_factor,
      "car_gas_scale": self.car_gas_per_pcm_gas,
      "creep_factor": self.creep_factor,
      "wind_factor": float(self.windfactor),
      "sat_accel": self.sat_accel,
      "launch_scale": self.launch_scale,
      "launch_gas": self.gas_launch,
      "launch_dv_break": self.dv_break,
      "brake_gain": dict(self.brake_gain.values),
      "brake_coast": dict(self.brake_coast.values),
      "gas_factor": dict(self.gas_factors_nomaxspeed),
      "gas_alpha": dict(self.gas_alphas_nomaxspeed),
      "speed_factor": dict(self.speed_factors),
      "speed_alpha": dict(self.speed_alphas),
    }

  def _update_plan(self):
    if self.plan_sm is None:
      return
    self.plan_sm.update(0)
    if not self.plan_sm.alive['longitudinalPlan']:
      self.plan_accel_rising = False
      self.plan_accels = None
    elif self.plan_sm.updated['longitudinalPlan']:
      accels = list(self.plan_sm['longitudinalPlan'].accels)
      plan_accel = float(accels[0]) if len(accels) else 0.0
      self.plan_accel_rising = plan_accel > self.plan_accel
      self.plan_accel_negative = plan_accel < -1e-5
      self.plan_accel = plan_accel
      self.plan_accels = accels if len(accels) == len(PLAN_T_IDXS) else None

  def _gas_lookahead(self):
    if self.plan_accels is None:
      return 0.0
    now = np.interp(self.CP.longitudinalActuatorDelay, PLAN_T_IDXS, self.plan_accels)
    ahead = np.interp(self.gas_lookahead_s, PLAN_T_IDXS, self.plan_accels)
    return float(np.clip(ahead - now, -NIDEC_GAS_LOOKAHEAD_MAX, NIDEC_GAS_LOOKAHEAD_MAX))

  def _plan_until_gas(self):
    """The planned accel from CP.longitudinalActuatorDelay to when the gas answers, None without a live plan."""
    if self.plan_accels is None:
      return None
    return np.interp(np.linspace(self.CP.longitudinalActuatorDelay, self.gas_lookahead_s, 8), PLAN_T_IDXS, self.plan_accels).tolist()

  def _gas_request(self, accel):
    """The accel to ask the gas side for: actuators.accel, but no more than the plan during a launch.

    While the car waits for the PCM the plan falls behind and actuators.accel grows to catch up. The cap fades out
    over the launch recovery window. Only ever lowers a positive request, and does nothing without a live plan."""
    if self.plan_accels is None or accel <= 0.0:
      return accel
    plan = max(float(np.interp(self.CP.longitudinalActuatorDelay, PLAN_T_IDXS, self.plan_accels)), 0.0)
    trim = 1.0 if self.launch_active else self.launch_recovery_ticks / GAS_RECOVERY_TICKS
    return accel - trim * max(accel - plan, 0.0)

  def _launch_lead(self, general_lead):
    """PCM_SPEED lead (m/s) in the launch window, from the speed channel's lead for the plan."""
    lead = general_lead * self.launch_scale
    if self.launch_release_tick < 0:
      return lead
    since_release = self.launch_ticks - self.launch_release_tick
    if since_release < NIDEC_LAUNCH_KICK_TICKS:
      lead *= NIDEC_LAUNCH_KICK
    return lead + self._launch_stuck() * max(self.dv_break - lead, 0.0)

  def _too_much_to_learn_from(self, accel, a_ego, v_ego):
    """Whether the car falls short of accel (m/s2) because it can't do that much."""
    return self.follows_accel is not None and accel > a_ego and accel > float(np.interp(v_ego, *self.follows_accel))

  def _launch_gas(self, accel, hill_brake):
    """PCM_GAS for the launch."""
    gas_max = float(self.params.NIDEC_GAS_MAX)
    if self.launch_gas_top is None:
      return nidec_launch_gas(accel, self.gas_launch, gas_max)
    top = next(gas for gas, until in self.launch_gas_top if self.launch_gas_ticks * DT_CTRL < until)
    if self.launch_gas_ticks * DT_CTRL < self.launch_gas_top[0][1] and self.plan_accels is not None:
      # the plan starts near zero: the burst is for what it grows to
      accel = max(accel, float(np.max(np.interp(np.linspace(0.0, NIDEC_LAUNCH_BURST_LOOKAHEAD_S, 9), PLAN_T_IDXS, self.plan_accels))))
    gas = nidec_launch_gas(accel, self.gas_launch, top, NIDEC_LAUNCH_GAS_ACCEL) + NIDEC_LAUNCH_GAS_PER_HILL * max(hill_brake, 0.0)
    return min(gas + self._launch_stuck() * gas_max, gas_max)

  def _launch_stuck(self):
    """0 to 1 for a car that still stands well after the brake release."""
    if self.launch_release_tick < 0 or self.launch_move_tick >= 0:
      return 0.0
    since_release = self.launch_ticks - self.launch_release_tick
    return float(np.clip((since_release - NIDEC_BREAK_WAIT_TICKS) / NIDEC_BREAK_RAMP_TICKS, 0.0, 1.0))

  def _launch_measurable(self):
    return self.launch_move_tick >= 0 and self.launch_ticks - self.launch_move_tick > NIDEC_LAUNCH_BLIND_TICKS

  def _pedal_can_slow(self, accel, v_ego):
    """Whether coming off the gas slows the car enough, without the brake (accel in m/s2, hill included)."""
    hyst = NIDEC_PEDAL_COAST_HYST if self.braking else -NIDEC_PEDAL_COAST_HYST
    return v_ego > NIDEC_PEDAL_COAST_SPEED and accel > pedal_coast(v_ego) + hyst

  def _overshoot(self, a_ego, gas_ref):
    """Accel (m/s2) to take off the request because the car pulls harder than it was asked to."""
    if self.apply_brake_last > 0 or (self.launch_active and not self._launch_measurable()):
      return 0.0
    return NIDEC_OVER_KP * max(a_ego - max(gas_ref, 0.0), 0.0)

  def update(self, CC, CS, frame, send_brake):
    """One 100 Hz step. Returns (pcm_speed, pcm_gas, brake_cmd); brake_cmd is (apply_brake, pump_on,
    pcm_override) on brake frames (send_brake), else None."""
    actuators = CC.actuators
    self._update_plan()
    self.gas_lookahead = self._gas_lookahead() if CC.longActive else 0.0
    accel_req = self._gas_request(float(actuators.accel)) if CC.longActive else 0.0

    if len(CC.orientationNED) == 3:
      self.pitch = CC.orientationNED[1]
    hill_brake = math.sin(self.pitch) * ACCELERATION_DUE_TO_GRAVITY
    # within 2 m/s of the displayed set speed the PCM's own governor owns the acceleration, so no
    # learner may read the response there
    set_speed_governed = self.pedal is None and nidec_set_speed_governed(CS.out.vEgo, CS.out.cruiseState.speed)
    prior_windfactor = self.windfactor
    accel_valid = self.accel_valid.update(CS.out.vEgoRaw)
    # not engaged: no command is being answered, so the delayed reference starts at the car's own accel
    if CC.longActive:
      accel_delayed = self.plan_accel_delay.push(float(actuators.accel))
      gas_ref = self.gas_ref_delay.push(accel_req + self.gas_lookahead)
      gas_ref_braked = self.gas_ref_braked.push(self.apply_brake_last > 0)
    else:
      self.plan_accel_delay.reset(float(CS.out.aEgo))
      self.gas_ref_delay.reset(float(CS.out.aEgo))
      self.gas_ref_braked.reset(False)
      gas_ref = float(CS.out.aEgo)
      accel_delayed = float(CS.out.aEgo)

    # *** accel target and brake request ***
    if CC.longActive:
      if (actuators.longControlState in (LongCtrlState.pid, LongCtrlState.stopping)) and \
         (CS.out.vEgo > 1e-5 or actuators.accel > 1e-5) and (not CS.out.stockAeb) and (not CS.out.gasPressed):
        old_i = self.nidec_pid.i
        # aEgo answers the plan a brake delay ago while the brake is on, else the gas command a gas delay ago, if
        # there was one
        braking = self.apply_brake_last > 0
        if braking:
          pid_accel_ref = accel_delayed
        elif gas_ref_braked:
          pid_accel_ref = min(accel_delayed, max(gas_ref, 0.0))
        else:
          pid_accel_ref = gas_ref
        if braking:
          eased = max(self.nidec_pid.i, 0.0) / max(-accel_req, 0.1)
          self.brake_ease_share = max(float(np.interp(CS.out.vEgo, NIDEC_BRAKE_EASE_BP, [0., NIDEC_BRAKE_EASE_SHARE])),
                                      min(self.brake_ease_share, eased))
        else:
          self.brake_ease_share = 0.0
        self.nidec_pid.pos_limit = max(self.gas_pid_limit if not braking else NIDEC_PID_POS_LIMIT, -self.brake_ease_share * accel_req)
        # no error where aEgo is the speed filter answering a wheel speed sensor edge (see NidecAccelValid)
        pid_error = pid_accel_ref - CS.out.aEgo if (accel_valid or actuators.accel >= 1e-5) else 0.0
        if not self.soft_stop.learn_ok:
          pid_error = 0.0  # the soft landing brakes less than asked on purpose
        if not braking:
          pid_error *= self.gas_pid_scale
        self.nidec_pid_factor = self.nidec_pid.update(error=pid_error, speed=CS.out.vEgo)
        # don't drop the integral at the launch lurch, nor for the rest of a launch window: it would only
        # hand an offset to the brake at window exit
        if actuators.accel >= 1e-5 and (CS.out.vEgo < 1.0 or self.launch_active):
          self.nidec_pid_factor = self.nidec_pid.i = max(old_i, self.nidec_pid.i)
        elif not braking and self.tap_hold_ticks > 0 and hill_brake > NIDEC_TAP_DOWNHILL:
          self.nidec_pid_factor = self.nidec_pid.i = min(old_i, self.nidec_pid.i)
        self.accel = float(accel_req + self.nidec_pid_factor)
        if actuators.accel > 0.0:
          # The integral may take the gas away but never brake while the plan accelerates. The PCM answers ~1 s
          # late, so after an overshoot the integral is still pushing down when the car is already slowing: on the
          # Civic plant identified from real drives that braked ~1.2 s per city run with the plan positive and set
          # up a ~5 s surge cycle (accel ripple 0.40 m/s2 -> 0.33 without it, no brake taps, tracking 0.53 -> 0.48).
          self.accel = max(self.accel, 0.0)
        adjust_accel = self.accel + hill_brake

        gas_error = self.accel - CS.out.aEgo
        wind_adjust = 1 + self.wind_brake(CS.out.vEgo) / 1000
        if self.pedal is None and not set_speed_governed and not self._too_much_to_learn_from(self.accel, CS.out.aEgo, CS.out.vEgo):
          self.windfactor = np.clip(self.windfactor * (wind_adjust if (gas_error > 0) else 1.0 / wind_adjust), 0.1, 3.0)
        gas_pedal_force = self.accel
        if gas_pedal_force <= 0.0:  # don't reduce windfactor while braking, allow increases
          self.windfactor = max(self.windfactor, self.windfactor_before_brake)
        else:
          self.windfactor_before_brake = self.windfactor
        if not set_speed_governed:
          # drop back to the values learned away from the set speed
          self.gas_factors = dict(self.gas_factors_nomaxspeed)
          self.gas_alphas = dict(self.gas_alphas_nomaxspeed)
        if gas_pedal_force >= self.params.BOSCH_ACCEL_MAX:
          # don't increase gasfactor nor windfactor at accel max, allow decreases
          for band in self.gas_factors:
            self.gas_factors[band] = min(self.gas_factors[band], self.gas_factors_before_gasmax[band])
          self.windfactor = min(self.windfactor, self.windfactor_before_gasmax)
        else:
          self.gas_factors_before_gasmax = dict(self.gas_factors)
          self.windfactor_before_gasmax = self.windfactor
      else:
        self.accel = float(accel_req + self.nidec_pid_factor)
        adjust_accel = self.accel + hill_brake

      if (CS.out.brakePressed or CS.out.gasPressed or CS.out.vEgo < 1e-5) and (self.nidec_pid.i <= 0.01):
        self.nidec_pid.i += 0.01  # clear out the integral while ACC is not controlling the car

      # inside a launch window the brake target is the plan alone: the hill and creep terms are holds,
      # and on a downhill stop they kept the brake on until the plan beat the grade
      if self.launch_active:
        brake = compute_brake_nidec(self.accel, CS.out.vEgo, 0.0)
      else:
        brake = compute_brake_nidec(adjust_accel, CS.out.vEgo, self.creep_factor)
      if (actuators.longControlState == LongCtrlState.pid) and (not CS.out.stockAeb) and (not CS.out.gasPressed) \
         and CS.out.vEgo >= 1e-5 and (self.pedal is not None or CS.out.vEgo <= CS.out.cruiseState.speed - 2.):
        self.creep_factor = 0.0
      if actuators.longControlState == LongCtrlState.pid and not CS.out.stockAeb and hill_brake > NIDEC_TAP_DOWNHILL:
        brake = self.tap_release.update(brake, self.braking, CS.out.vEgo, self._plan_until_gas())
      if self.pedal is not None and self._pedal_can_slow(adjust_accel, CS.out.vEgo):
        brake = 0.0
    else:
      self.accel = 0.0
      adjust_accel = 0.0
      brake = 0.0
    if CS.out.gasPressed or not CC.longActive:
      self.nidec_pid.reset()

    pre_limit_brake, self.braking, self.brake_steady = actuator_hysteresis(brake, self.braking, self.brake_steady)
    self.brake_rated = rate_limit(pre_limit_brake, self.brake_rated, -2., 3 * DT_CTRL)
    self.brake_last = self.brake_shaper.update(self.brake_rated)

    self._update_launch(CC, CS, gas_ref, hill_brake)

    pcm_speed, pcm_accel = 0.0, 0
    if self.pedal is None:
      pcm_speed, pcm_accel = self._update_pcm(CC, CS, accel_req, adjust_accel, gas_ref, hill_brake, set_speed_governed, prior_windfactor)

    # *** brake (50 Hz) ***
    brake_cmd = None
    if send_brake:
      brake_cmd, pcm_speed = self._update_brake(CC, CS, frame, hill_brake, accel_valid, set_speed_governed, pcm_speed)
      if self.pedal is not None:
        self.new_accel = 0
        # never with the brake, neither openpilot's nor the car's own emergency braking, and only in a forward gear. A fault clears
        # with a command without gas
        gas_accel = float(self.accel) + self.gas_lookahead + hill_brake - self._overshoot(CS.out.aEgo, gas_ref)
        self.pedal.update(gas_accel, CS.out.vEgo, CC.longActive and self.apply_brake_last == 0 and not CS.out.stockAeb and
                          CS.out.gearShifter in FORWARD_GEARS and actuators.longControlState != LongCtrlState.stopping and
                          not CS.pedal_fault)

    if frame % SAVE_PERIOD_FRAMES == 0:
      self.store.save(self.learned_values())

    self.pcm_accel = pcm_accel
    return pcm_speed, self.new_accel, brake_cmd

  def _update_pcm(self, CC, CS, accel_req, adjust_accel, gas_ref, hill_brake, set_speed_governed, prior_windfactor):
    """Gas through the PCM's cruise control: returns the PCM_SPEED and the PCM_GAS wanted, self.new_accel is the PCM_GAS sent."""
    wind_brake_ms2 = np.interp(CS.out.vEgo, [0.0, 13.4, 22.4, 31.3, 40.2], [0.000, 0.049, 0.136, 0.267, 0.441])
    # *** gas: PCM_SPEED lead and PCM_GAS cap ***
    max_accel = np.interp(CS.out.vEgo, self.params.NIDEC_MAX_ACCEL_BP, self.params.NIDEC_MAX_ACCEL_V)
    gas_w = band_weights(NIDEC_GAS_BANDS, CS.out.vEgo)
    speed_w = band_weights(NIDEC_SPEED_BANDS, CS.out.vEgo)
    sf_eff = sum(w * self.speed_factors[band] for band, w in speed_w.items())
    alpha_eff = sum(w * self.speed_alphas[band] for band, w in speed_w.items())
    gas_accel = 0.0
    over = self._overshoot(CS.out.aEgo, gas_ref)
    if not CC.longActive:
      if CC.enabled and CS.out.gasPressed and CS.car_gas_available:
        # driver-gas override: mirror the applied pedal on the wire like stock does, instead of zero. Zero
        # tells the PCM "no torque", its pedal tracker unwinds, and the release starts from scratch
        # (pedal stayed 0 until ~2 s after release). Needs the matching ACC_HUD allowance in panda safety.
        pcm_speed = float(np.clip(CS.out.vEgo, 0.0, 100.0))
        pcm_accel = int(np.clip(CS.car_gas / max(self.car_gas_per_pcm_gas, 1e-3), 0.0, self.params.NIDEC_GAS_MAX))
      else:
        pcm_speed = 0.0
        pcm_accel = 0
    else:
      if self.launch_active:
        launch_accel = max(accel_req + self.gas_lookahead - over, 0.0)
        speed_lead = self._launch_lead(nidec_speed_lead_mps(sf_eff, launch_accel, alpha_eff))
      else:
        speed_lead = nidec_speed_lead_mps(sf_eff, float(self.accel) + self.gas_lookahead - over, alpha_eff)
      pcm_speed = float(np.clip(CS.out.vEgo + speed_lead, 0.0, 100.0))
      gas_accel = adjust_accel + self.gas_lookahead + wind_brake_ms2 * self.windfactor
      gf_eff = sum(w * self.gas_factors[band] for band, w in gas_w.items())
      ga_eff = sum(w * self.gas_alphas[band] for band, w in gas_w.items())
      pcm_accel = int(np.clip((ga_eff + gas_accel * gf_eff / 1.44) / max_accel, 0.0, 1.0) * self.params.NIDEC_GAS_MAX)
      if self.reopen.update(float(self.accel) + self.gas_lookahead + hill_brake - over, CS.out.vEgo, CS.car_gas) and not set_speed_governed:
        pcm_speed = max(pcm_speed, CS.out.vEgo + NIDEC_REOPEN_LEAD)
        pcm_accel = max(pcm_accel, NIDEC_REOPEN_GAS)
      if pcm_accel > 0:
        pcm_speed = max(pcm_speed, 1.0)  # prevent a fault: always send a positive speed with gas
    max_speedcontrol = pcm_speed > 99.999
    prior_speed_factors = dict(self.speed_factors)
    prior_speed_alphas = dict(self.speed_alphas)

    # feedforward for the PCM's decaying-average gas: lead the smoothing with 1/average_factor. Inside a
    # recovery window the rise clip opens to the stock launch envelope while the wire is below target.
    prior_accel = int(self.new_accel)
    max_increase = 7 if (self.gas_recovery_ticks > 0 and prior_accel < pcm_accel) else 2  # per 100 Hz tick
    # without a pedal reading the smoothing learner can't run; use a fixed factor
    effective_average_factor = self.average_factor if CS.car_gas_available else 0.5
    self.new_accel = int((pcm_accel - self.prior_gas_average * (1 - effective_average_factor)) / effective_average_factor)
    self.new_accel = int(np.clip(self.new_accel, 0, min(prior_accel + max_increase, self.params.NIDEC_GAS_MAX)))
    if self.launch_active:
      # gas seed: the learned launch gas at once (stock jumps to 104-114 in one frame), more for a
      # strong plan. The gas+brake guard keeps the wire at 0 while the brake is still on. Wheel speeds have
      # no sign: a car that rolled back on a hill reads zero again on its way forward, and must keep its gas.
      launch_seed = self._launch_gas(accel_req + self.gas_lookahead, hill_brake)
      self.new_accel = int(min(launch_seed, self.params.NIDEC_GAS_MAX))
    elif self.launch_rolling_off:
      roll = float(np.interp(CS.out.vEgo, NIDEC_LAUNCH_ROLL_BP, [0., 1.]))
      launch_gas = self._launch_gas(accel_req + self.gas_lookahead, hill_brake)
      self.new_accel = int(min(self.new_accel, launch_gas + roll * (self.params.NIDEC_GAS_MAX - launch_gas)))
    self.average_factor_sens = (self.new_accel - self.prior_gas_average) + (1 - effective_average_factor) * self.average_factor_sens
    self.prior_gas_average = self.prior_gas_average * (1 - effective_average_factor) + (self.new_accel * effective_average_factor)

    # gas learners, only where the wire is between its rails (a pinned wire can't show what more gas does)
    if (0 < self.new_accel < self.params.NIDEC_GAS_MAX) and (not CS.out.gasPressed) and \
       (self.apply_brake_last == 0) and (not self.launch_active) and (self.gas_recovery_ticks == 0) and \
       (not self._too_much_to_learn_from(self.accel, CS.out.aEgo, CS.out.vEgo)):
      gasfactor_error = self.accel - CS.out.aEgo
      gf_growth = 0.0001 * gasfactor_error * gas_accel
      for band, w in gas_w.items():
        self.gas_alphas[band] = float(np.clip(self.gas_alphas[band] + w * 0.0001 * gasfactor_error / 4.8, -3.0, 3.0))
        self.gas_factors[band] = float(np.clip(self.gas_factors[band] * (1 + w * gf_growth), 0.1, 5.0))

    self._update_speed_channel(CC, CS, sf_eff, speed_w, set_speed_governed, prior_accel, max_speedcontrol,
                               prior_speed_factors, prior_speed_alphas, prior_windfactor)
    return pcm_speed, pcm_accel

  def _update_launch(self, CC, CS, gas_ref, hill_brake):
    """Launch window: engaged standstill with a positive plan, until moving (>1.5 m/s) or 3 s. Measurements
    are collected per tick; the learners update once at a clean exit (driver input or a negative plan
    aborts and learns nothing)."""
    actuators = CC.actuators
    if not self.launch_active:
      if CC.longActive and (not CS.out.gasPressed) and (not CS.out.brakePressed) and \
         (CS.out.vEgo < 0.1) and (actuators.accel > 0.05):
        self.launch_active = True
        self.launch_ticks = 0
        self.launch_release_tick = -1
        self.launch_move_tick = -1
        self.launch_lurch_sum = 0.0
        self.launch_lurch_n = 0
        self.launch_err_sum = 0.0
        self.launch_err_n = 0
        self.launch_ceiling_ticks = 0
    else:
      self.launch_ticks += 1
      if (self.launch_release_tick < 0) and (self.apply_brake_last == 0):
        self.launch_release_tick = self.launch_ticks
      if (self.launch_move_tick < 0) and (CS.out.vEgo > 0.1):
        self.launch_move_tick = self.launch_ticks
      if (self.launch_move_tick >= 0) and (10 <= self.launch_ticks - self.launch_move_tick <= 50):
        # lurch: SUSTAINED accel beyond the plan 0.1-0.5 s after breakaway (the first frames spike from
        # wheel speed quantization)
        self.launch_lurch_sum += CS.out.aEgo - actuators.accel
        self.launch_lurch_n += 1
      if self._launch_measurable():
        self.launch_err_sum += gas_ref - CS.out.aEgo
        self.launch_err_n += 1
        # ceiling binding: engine running and the applied pedal near the commanded seed
        if (CS.engine_rpm > 500) and (CS.car_gas >= 0.8 * self.car_gas_per_pcm_gas * self.gas_launch):
          self.launch_ceiling_ticks += 1
      launch_aborted = (not CC.longActive) or CS.out.gasPressed or CS.out.brakePressed or (actuators.accel < -0.05)
      launch_done = (CS.out.vEgo > 1.5) or (self.launch_ticks >= 300)
      if launch_aborted or launch_done:
        if launch_done and not launch_aborted and self.pedal is None:
          # dv_break: motion more than 1.5 s after brake release (or none 2 s after) grows it, sustained
          # overshoot after breakaway shrinks it
          never_moved = (self.launch_move_tick < 0) and (self.launch_release_tick >= 0) and \
                        (self.launch_ticks - self.launch_release_tick > 200)
          launch_slow = never_moved or ((self.launch_move_tick >= 0) and (self.launch_release_tick >= 0) and
                                        (self.launch_move_tick - self.launch_release_tick > 150))
          if launch_slow:
            self.dv_break *= 1.05
          launch_lurch = (self.launch_lurch_sum / self.launch_lurch_n) if self.launch_lurch_n > 0 else 0.0
          if launch_lurch > 0.5:
            self.dv_break *= (1 - 0.05 * min(launch_lurch, 2.0))
          self.dv_break = float(np.clip(self.dv_break, 2.0, 12.0))
          # undershoot with the pedal riding the seed means more gas; without that evidence it belongs to
          # the speed lead. Overshoot shrinks both. Not on a hill, where the grade is most of the error.
          if self.launch_err_n > 50 and abs(hill_brake) < 0.3:
            launch_err = self.launch_err_sum / self.launch_err_n
            if launch_err > 0.15 and self.launch_ceiling_ticks > 0.5 * self.launch_err_n:
              self.gas_launch *= 1.03
            else:
              self.launch_scale *= 1 + NIDEC_LAUNCH_LEARN * float(np.clip(launch_err, -0.5, 0.5))
              if launch_err < -0.15:
                self.gas_launch *= 0.99
            self.gas_launch = float(np.clip(self.gas_launch, LAUNCH_GAS_MIN, self.params.NIDEC_GAS_MAX))
            self.launch_scale = float(np.clip(self.launch_scale, NIDEC_LAUNCH_SCALE_MIN, NIDEC_LAUNCH_SCALE_MAX))
        self.launch_active = False
        if launch_done and not launch_aborted:
          self.gas_recovery_ticks = GAS_RECOVERY_TICKS
          self.launch_recovery_ticks = GAS_RECOVERY_TICKS

    if self.launch_active:
      self.launch_rolling_off = self.launch_gas_top is not None
    elif not CC.longActive or CS.out.gasPressed or self.apply_brake_last > 0 or CS.out.vEgo >= NIDEC_LAUNCH_ROLL_BP[1]:
      self.launch_rolling_off = False
    # not launch_ticks: those stop with the launch window, a downhill start leaves it before the pattern is over
    waiting = self.launch_active and self.launch_ticks == 0
    self.launch_gas_ticks = 0 if waiting or self.apply_brake_last > 0 else self.launch_gas_ticks + 1
    self.gas_recovery_ticks = max(self.gas_recovery_ticks - 1, 0)
    self.tap_hold_ticks = max(self.tap_hold_ticks - 1, 0)
    self.launch_recovery_ticks = max(self.launch_recovery_ticks - 1, 0)
    # driver-gas override release
    if CC.enabled and self.gas_pressed_prev and (not CS.out.gasPressed):
      self.gas_recovery_ticks = GAS_RECOVERY_TICKS
    self.gas_pressed_prev = CS.out.gasPressed
    # engage while rolling (standstill engages belong to the launch governor)
    if CC.longActive and (not self.long_active_prev) and (CS.out.vEgo > 0.1) and (not self.launch_active):
      self.gas_recovery_ticks = GAS_RECOVERY_TICKS
    self.long_active_prev = CC.longActive

  def _update_speed_channel(self, CC, CS, sf_eff, speed_w, set_speed_governed, prior_accel, max_speedcontrol,
                            prior_speed_factors, prior_speed_alphas, prior_windfactor):
    """PCM_GAS smoothing and pedal-scale learners, the speed-channel ceiling, and the speed factor/alpha."""
    # the delay line and filter run every frame: the frame the servo answers now must be on record
    accel_lag, gas_pinned, lag_learn_ok = self.speed_cmd_hist[0]
    self.speed_cmd_hist.append((float(self.accel) + self.gas_lookahead, self.new_accel >= self.params.NIDEC_GAS_MAX,
                                (not CS.out.gasPressed) and (self.apply_brake_last == 0) and CC.longActive and
                                (not self.launch_active) and (self.gas_recovery_ticks == 0)))
    self.a_ego_filt += NIDEC_AEGO_FILTER_ALPHA * (CS.out.aEgo - self.a_ego_filt)
    if CS.out.gasPressed or self.apply_brake_last != 0:
      return

    # errors against the lagged command; the raw error drives the gradient learners, the filtered one the
    # ceiling gates
    speedfactor_error = accel_lag - CS.out.aEgo
    speedfactor_error_f = accel_lag - self.a_ego_filt
    # the knee: where the responsive line sf*accel meets the ceiling sf*sat_accel, bounded to where a Nidec
    # servo can plausibly saturate (an unbounded knee collapsed the Pilot's speed factor to 0.086)
    dv_lead = sf_eff * accel_lag
    dv_sat = float(np.clip(sf_eff * self.sat_accel, NIDEC_DV_SAT_MIN, NIDEC_DV_SAT_MAX))
    in_sat = dv_lead > dv_sat
    # mirror image: below -DV_SAT_MIN the servo is at its coast floor (PCM_SPEED has no brake authority)
    in_coast = nidec_speed_channel_pinned(dv_lead, dv_sat) and not in_sat
    steady = CC.longActive and (not self.launch_active) and (self.gas_recovery_ticks == 0)

    # average_factor: direct system ID of the PCM's smoothing against the applied pedal, self-bounding.
    # Gated on engine running (pedal reading valid) and outside launch/recovery windows.
    if steady and (CS.out.vEgo > 1e-5) and CS.car_gas_available and (CS.engine_rpm > 500):
      # pedal per PCM_GAS, from the wire command on a steady wire
      wire_gas = float(self.new_accel)
      if (wire_gas > 20.0) and (CS.car_gas > 5.0) and (abs(wire_gas - prior_accel) <= 1.0):
        self.car_gas_per_pcm_gas += 0.0005 * (CS.car_gas / wire_gas - self.car_gas_per_pcm_gas)
      self.car_gas_per_pcm_gas = max(0.00001, self.car_gas_per_pcm_gas)
      gas_measured = CS.car_gas / self.car_gas_per_pcm_gas
      averagefactor_error = (gas_measured - self.prior_gas_average) / self.params.NIDEC_GAS_MAX
      averagefactor_step = 0.005 * averagefactor_error * self.average_factor_sens / self.params.NIDEC_GAS_MAX
      # 0.0001/tick cap: faster swung rail to rail on real pedal noise
      self.average_factor = float(np.clip(self.average_factor + np.clip(averagefactor_step, -0.0001, 0.0001), NIDEC_AVERAGE_FACTOR_MIN, 1.0))

    # ceiling learner: the car beating the estimate for a second raises it (fast); a deficit lowers it only
    # when the channel is provably maxed (wire pinned, lead past the knee floor, settled undershoot), 10x
    # slower unless the lead is past DV_SAT_MAX. Never near the set speed, where the PCM's governor answers.
    # Never from a launch either: its surge taught the Civic a ceiling of 1.7 m/s2 where it holds 1.2, and every
    # plan in between then wound the speed factors and alphas up to their limits.
    if (self.a_ego_filt > self.sat_accel) and steady:
      self.sat_excess_frames += 1
    else:
      self.sat_excess_frames = 0
    lead_maxed = dv_lead > NIDEC_DV_SAT_MAX
    if lag_learn_ok and gas_pinned and (self.a_ego_filt < self.sat_accel) and (not set_speed_governed) and \
       (lead_maxed or ((dv_lead >= NIDEC_DV_SAT_MIN) and (speedfactor_error_f > 0.1))) and steady:
      self.sat_deficit_frames += 1
    else:
      self.sat_deficit_frames = 0
    if self.sat_excess_frames > 100:
      sat_rate = 0.002
    elif self.sat_deficit_frames > 150:
      sat_rate = 0.002 if lead_maxed else 0.0002
    else:
      sat_rate = 0.0
    if sat_rate > 0.0:
      self.sat_accel = float(np.clip(self.sat_accel + sat_rate * (self.a_ego_filt - self.sat_accel),
                                     NIDEC_SAT_ACCEL_MIN, self.params.NIDEC_ACCEL_MAX - 0.1))

    # speed factor and alpha, per band by hat weight; not in launch/recovery windows (gas-channel dead
    # time there is not servo response) nor near the set speed
    if lag_learn_ok and steady and (CS.out.vEgo > 1e-5) and (not set_speed_governed) and \
       (not self._too_much_to_learn_from(accel_lag, CS.out.aEgo, CS.out.vEgo)):
      if (speedfactor_error > 0) and (dv_lead > NIDEC_DV_SAT_MAX):
        # beyond DV_SAT_MAX surplus lead does nothing: bleed toward the clip instead of growing
        sf_growth = -min(0.0005 * (dv_lead - NIDEC_DV_SAT_MAX), 0.005)
      else:
        sf_growth = 0.001 * speedfactor_error * accel_lag
      for band, w in speed_w.items():
        self.speed_factors[band] = float(np.clip(self.speed_factors[band] * (1 + w * sf_growth),
                                                 NIDEC_SPEED_FACTOR_MIN, NIDEC_SPEED_FACTOR_MAX))
        alpha_delta = w * 0.001 * speedfactor_error
        # don't drag alpha down while the plan already asks for accel: after a lead or brake event the
        # lagged error stays negative for ~1 s and poisoned alpha into a hold-speed state
        if self.accel > 0.05 and alpha_delta < 0.0:
          alpha_delta = 0.0
        self.speed_alphas[band] = float(np.clip(self.speed_alphas[band] + alpha_delta, -NIDEC_SPEED_ALPHA_MAX, NIDEC_SPEED_ALPHA_MAX))
    if max_speedcontrol or in_sat or in_coast:
      # speed channel saturated either way: only reductions may be learned
      for band in self.speed_factors:
        self.speed_factors[band] = min(prior_speed_factors[band], self.speed_factors[band])
        self.speed_alphas[band] = min(prior_speed_alphas[band], self.speed_alphas[band])
      self.windfactor = min(prior_windfactor, self.windfactor)

  def _update_brake(self, CC, CS, frame, hill_brake, accel_valid, set_speed_governed, pcm_speed):
    actuators = CC.actuators
    ts = frame * DT_CTRL

    # the brake only adds what the car doesn't shed by itself (NidecBrakeCoast), and what the learners make
    # of the request is never less than the unlearned brake (nidec_brake_floor)
    coast_brake = float(np.clip(self.brake_last - self.brake_coast.at(CS.out.vEgo) / NIDEC_BRAKE_ACCEL_SCALE, 0.0, 1.0))
    brake_floor = nidec_brake_floor(self.brake_last, self.wind_brake(CS.out.vEgo))
    apply_brake, floor_bound = nidec_brake_guard(coast_brake, nidec_brake_scale(self.brake_pid_factor, coast_brake), brake_floor)
    brake_accel_delayed, apply_brake_delayed, v_ego_delayed, brake_requested_delayed, floor_bound_delayed = \
      self.brake_cmd_delay.push((float(self.accel), float(apply_brake), float(CS.out.vEgo), self.brake_last > 0, floor_bound))
    gas_off = self.new_accel == 0 if self.pedal is None else self.pedal.gas == 0.0
    self.gas_off_time = self.gas_off_time + 2 * DT_CTRL if gas_off else 0.0
    if (actuators.longControlState == LongCtrlState.pid) and (CS.out.vEgo > 1e-5) and (not CS.out.stockAeb) and accel_valid and \
       self.soft_stop.learn_ok and \
       (not ((self.accel >= 1e-5) and CS.out.vEgo < 1.0)):  # don't wind the integrators at the launch lurch
      # delivered accel vs the command a brake delay ago, learned by the speed nodes the car was at then:
      # weighted by the brake it teaches the gain (slope); at light or fully absorbed braking the coast decel
      brake_error = brake_accel_delayed - CS.out.aEgo
      # no weaker brake is learned from the floor, nor from low speed (then or now)
      no_weaken = floor_bound_delayed or nidec_brake_low_speed(min(v_ego_delayed, CS.out.vEgo))
      if apply_brake > 0:
        self.brake_gain.update(nidec_brake_gain_error(brake_error, apply_brake_delayed, no_weaken), v_ego_delayed, 2 * DT_CTRL)
      if CC.longActive and (not CS.out.gasPressed) and (not CS.out.brakePressed):
        coast_error = nidec_brake_coast_error(brake_error, apply_brake_delayed, brake_requested_delayed, self.gas_off_time, no_weaken)
        self.brake_coast.update(coast_error, v_ego_delayed, 2 * DT_CTRL)
    self.brake_pid_factor = self.brake_gain.at(CS.out.vEgo)
    brakefactor = nidec_brake_scale(self.brake_pid_factor, float(apply_brake))
    apply_brake = max(apply_brake, brake_floor / brakefactor)  # the gain has just learned
    if actuators.longControlState == LongCtrlState.stopping:
      apply_brake = nidec_stopping_brake(apply_brake * brakefactor, self.last_applied_brake,
                                         nidec_stopping_hold(hill_brake), 2 * DT_CTRL) / brakefactor
    wire_brake = min(apply_brake * brakefactor, 1.0)
    speed_valid = CS.out.vEgoRaw >= NIDEC_WHEEL_SPEED_MIN
    if CC.longActive:
      wire_brake = nidec_brake_no_release(wire_brake, self.last_applied_brake, CS.out.vEgo, actuators.accel)
      wire_brake = self.soft_stop.update(wire_brake, self.last_applied_brake, CS.out.vEgo, speed_valid, actuators.accel, hill_brake)
    else:
      self.soft_stop.reset()
    # stopped or about to, without a plan to go: the grade must be held, not taken off the brake
    if CC.longActive and (not CS.out.gasPressed) and (actuators.accel <= 0.0):
      hold_share = self.soft_stop.hold_share(CS.out.vEgo, actuators.longControlState == LongCtrlState.stopping)
      wire_brake = nidec_uphill_hold(wire_brake, self.last_applied_brake, hill_brake, 2 * DT_CTRL, hold_share)
    self.last_applied_brake = wire_brake
    apply_brake = int(np.clip(wire_brake * self.params.NIDEC_BRAKE_MAX, 0, self.params.NIDEC_BRAKE_MAX - 1))
    pump_on, self.last_pump_ts = brake_pump_hysteresis(apply_brake, self.apply_brake_last, self.last_pump_ts, ts)

    # release the brake at the factory's 32 counts/frame while engaged; after disengage panda safety
    # requires zero brake at once
    if CC.longActive:
      apply_brake = max(self.apply_brake_last - 32, apply_brake)

    pcm_override = CC.longActive or CS.out.stockAeb
    # no concurrent gas and brake (faults), and no gas while the driver presses it without a pedal reading
    if (apply_brake > 0) or (CS.out.gasPressed and not CS.car_gas_available):
      self.new_accel = 0
    if apply_brake > 0:
      pcm_speed = 0.0

    # openpilot brake release: the gas channel restarts from a dead state, like an override release
    if (self.apply_brake_last > 0) and (apply_brake == 0) and CC.longActive and (not self.launch_active):
      self.gas_recovery_ticks = GAS_RECOVERY_TICKS
      self.tap_hold_ticks = NIDEC_TAP_HOLD_TICKS
      # with a comma pedal the gas starts clean: what a weak brake needed would be too much gas
      self.nidec_pid.i = max(self.nidec_pid.i, 0.0) if self.pedal is None else 0.0
      if CS.car_gas_available and self.pedal is None:  # nothing else shows when the throttle is open
        self.reopen.start()

    if not set_speed_governed:
      self.gas_factors_nomaxspeed = dict(self.gas_factors)
      self.gas_alphas_nomaxspeed = dict(self.gas_alphas)
    else:
      # near the set speed keep the lower of the stored and current values
      for band in self.gas_factors:
        self.gas_factors_nomaxspeed[band] = min(self.gas_factors_nomaxspeed[band], self.gas_factors[band])
        self.gas_alphas_nomaxspeed[band] = min(self.gas_alphas_nomaxspeed[band], self.gas_alphas[band])

    # release gas boost: full gas while the planner is already rising out of a brake event
    if nidec_plan_boost_trigger(self.plan_accel, self.plan_accel_rising, apply_brake, CS.out.standstill):
      self.nidec_gas_boost = True
    if (not CC.longActive) or ((CS.out.aEgo >= actuators.accel) and (apply_brake == 0)) or \
       (apply_brake > self.apply_brake_last) or self.plan_accel_negative:
      self.nidec_gas_boost = False
    # upstream mdx-pedaltest puts the boost on the wire while the brake is still on; here the no gas with
    # brake guard wins, so the boost starts the frame the brake is released. Only when the plan wants full
    # gas anyway: on a gentle one (stop-and-go) it overshoots the plan and the brake comes back on, over and over.
    # Never in a launch window, which has its own gas
    if self.nidec_gas_boost and apply_brake == 0 and (not self.launch_active) and \
       self.accel + self.gas_lookahead >= NIDEC_LAUNCH_GAS_FULL_ACCEL:
      self.new_accel = self.params.NIDEC_GAS_MAX
      if pcm_speed > 0:
        pcm_speed = 100.0

    self.apply_brake_last = apply_brake
    return (apply_brake, pump_on, pcm_override), pcm_speed
