"""Pure Nidec longitudinal helpers (importable without openpilot).

From mvl-boston/opendbc mdx-pedaltest (a446f930b); see nidec_long.py.
"""
from collections import deque

import numpy as np

# Keep in sync with opendbc/car/honda/nidec_long.py
NIDEC_MIN_ACCEL_SPEED_LEAD = 0.35
# m/s of lead below which the servo is never treated as saturated (see NIDEC_DV_SAT_MIN in nidec_long)
NIDEC_DV_SAT_MIN = 2.5
# m/s below the displayed set speed where the PCM's own set-speed governor takes over (see
# nidec_set_speed_governed); the gas-channel learners have always used this margin
NIDEC_SET_SPEED_MARGIN = 2.0

# Speed nodes (m/s) of the brake gain (see NidecBrakeGain). Dense at the bottom, where the decel a
# unit of brake command delivers changes fastest.
NIDEC_BRAKE_BANDS = (
  ("005", 0.5),
  ("015", 1.5),
  ("030", 3.0),
  ("050", 5.0),
  ("080", 8.0),
  ("120", 12.0),
  ("170", 17.0),
  ("250", 25.0),
)
NIDEC_BRAKE_GAIN_KI = 2.0
# the gain applied on the wire is 1 + factor, same as the old nidec_brake_pid (neg_limit 0): never below 1.0
NIDEC_BRAKE_GAIN_MIN = 0.0
NIDEC_BRAKE_GAIN_MAX = 4.0
# Coast decel (see NidecBrakeCoast): m/s2 the car sheds by itself while the brake request is up,
# taken off the request. The gas channel's alpha/factor pair on the brake side: this is the offset,
# the brake gain is the slope.
NIDEC_BRAKE_COAST_KI = 0.5  # m/s2 of coast decel per second per m/s2 of error
NIDEC_BRAKE_COAST_MIN = 0.0  # never negative: that would hold brake against a zero request (launch)
NIDEC_BRAKE_COAST_MAX = 1.5
# normalized brake at which the coast decel stops learning: at light braking an error is mostly
# offset, at heavy braking mostly gain, and the gain learner is already weighted by the brake
NIDEC_BRAKE_COAST_LEARN_MAX_BRAKE = 0.5
# seconds the gas wire must have been at zero before the coast decel learns. After a gas cut the
# engine keeps pulling while it runs down: MDX 3G, 160 gas cuts above 10 m/s on routes
# 3792d010590cb83a/00000279, /0000028c and /000002b1, aEgo is still 0.6 m/s2 above its settled
# value 0.4 s after the cut, 0.15 at 1.0 s, 0.09 at 1.2 s and settled at 1.5 s.
NIDEC_BRAKE_COAST_GAS_OFF_MIN = 1.5
# normalized brake per m/s2 (compute_gb_honda_nidec)
NIDEC_BRAKE_ACCEL_SCALE = 4.8


def nidec_speed_lead_mps(sf_eff: float, accel: float, alpha_eff: float) -> float:
  """PCM_SPEED lead (m/s) from the speed-channel blend."""
  speed_lead = sf_eff * accel + alpha_eff
  if accel > 0.05:
    speed_lead = sf_eff * accel + max(alpha_eff, -sf_eff * accel + NIDEC_MIN_ACCEL_SPEED_LEAD)
  return speed_lead


# Launch window (see nidec_launch_gas). The fixed template
# (gas seed 100, lead 7.9 m/s) delivered 0.54-0.71 m/s2 on 8 of 9 MDX 3G launches on routes
# 3792d010590cb83a/00000279, /00000283, /0000028c and /000002b1 (1.04 on the ninth, engine running
# on a -3.6 deg grade) against plans of 0.2 to 1.56 m/s2.
NIDEC_LAUNCH_TEMPLATE_ACCEL = 0.6
# plan at and above which the gas seed is the full wire
NIDEC_LAUNCH_GAS_FULL_ACCEL = 1.2


def _interp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
  return y0 + (y1 - y0) * min(max((x - x0) / (x1 - x0), 0.0), 1.0)


def nidec_plan_boost_trigger(plan_accel: float, plan_accel_rising: bool, apply_brake: float, standstill: bool) -> bool:
  """Arm the release gas boost from the planner's accels[0] instead of the brake command.

  Only while openpilot is still braking, so a rising plan in ordinary cruise never asks for
  full gas. At standstill the plan must also be positive: plan noise under a stopped lead
  would otherwise latch the boost for the whole hold."""
  if not plan_accel_rising or apply_brake <= 0:
    return False
  return plan_accel > 0.0 or not standstill


def nidec_launch_gas(accel: float, gas_launch: float, gas_max: float) -> float:
  """PCM_GAS seed in the launch window.

  The learned seed is what a plan up to NIDEC_LAUNCH_TEMPLATE_ACCEL gets. A stronger plan gets
  more, the full wire at NIDEC_LAUNCH_GAS_FULL_ACCEL: with the seed alone plans of 0.9-1.56 m/s2
  were answered with 0.6-0.9 until the window closed (routes 279 t=936, 28c t=2131, 2b1 t=415), and
  the seed cannot learn its way up on an engine-off launch (no pedal evidence).
  """
  return _interp(accel, NIDEC_LAUNCH_TEMPLATE_ACCEL, NIDEC_LAUNCH_GAS_FULL_ACCEL, gas_launch, max(gas_launch, gas_max))


def nidec_speed_channel_pinned(dv_lead: float, dv_sat: float, dv_coast: float = NIDEC_DV_SAT_MIN) -> bool:
  """True when the lead the servo is answering is past its responsive band in either direction.

  Above dv_sat the servo is at its acceleration ceiling, below -dv_coast it is at its coast floor
  (fuel cut; the PCM has no brake authority through PCM_SPEED). In both regions
  d(response)/d(speed factor) = 0, so tracking error there is not speed-factor information and
  the speed-channel learners may only reduce. The negative side matters on cars whose coast
  floor is shallow: CR-V 2015 (route a6354c3dcf16e7cf/25) coasts at -0.4 m/s2 for every lead
  from -1 to -40 m/s, so a -0.5 m/s2 plan undershoots forever and err*accel (both negative) was
  the dominant growth fuel that took the highway speed factor from 4 to 23-43.
  """
  return dv_lead > dv_sat or dv_lead < -dv_coast


def nidec_set_speed_governed(v_ego: float, v_cruise: float, margin: float = NIDEC_SET_SPEED_MARGIN) -> bool:
  """True when the PCM's own set-speed governor, not our wire, decides the acceleration.

  The Nidec PCM stops accelerating ~3% below the CRUISE_SPEED it displays regardless of PCM_SPEED
  and PCM_GAS (CR-V 2015 route a6354c3dcf16e7cf/25: 20 s of PCM_SPEED = vEgo + 11 m/s, gas 198,
  plan +0.7, car held at 116-117 kph with the display at 120; aEgo +0.5 at 95-113 kph, +0.02 at
  115-117, -0.05 at 117-119 under the same wire). Undershoot there is not plant information for
  any longitudinal learner: it collapsed sat_accel 0.69 -> 0.37 and pinned the speed alpha at its
  cap on that route. Uses the same 2 m/s margin the gas-channel learners already apply.
  """
  return v_ego >= v_cruise - margin


def nidec_band_weights(bands, v_ego: float) -> dict[str, float]:
  """Hat-function weights of piecewise-linear interpolation across the band nodes.

  Exactly the two nodes bracketing v_ego get nonzero weight (summing to 1); outside the grid the
  edge node gets all of it. The weights blend the per-band values into the value in use and gate
  how much each band learns from a frame.
  """
  weights = {band: 0.0 for band, _ in bands}
  if v_ego <= bands[0][1]:
    weights[bands[0][0]] = 1.0
  elif v_ego >= bands[-1][1]:
    weights[bands[-1][0]] = 1.0
  else:
    for (band_lo, spd_lo), (band_hi, spd_hi) in zip(bands[:-1], bands[1:], strict=True):
      if spd_lo <= v_ego <= spd_hi:
        frac = (v_ego - spd_lo) / (spd_hi - spd_lo)
        weights[band_lo] = 1.0 - frac
        weights[band_hi] = frac
        break
  return weights


def nidec_brake_scale(factor: float, brake: float) -> float:
  """Multiplier on the normalized brake request (gain = 1 + factor, minimum 1.0).

  brake is unused; kept so call sites can pass the request level if a speed-dependent scale is added
  later. Matches upstream nidec_brake_pid neg_limit 0: the learned addition never goes negative.
  """
  return 1.0 + max(factor, 0.0)


class NidecBandedIntegrator:
  """One clamped integrator per NIDEC_BRAKE_BANDS node, blended and taught by the hat weights."""

  def __init__(self, values: dict[str, float], k_i: float, lower: float, upper: float):
    self.k_i, self.lower, self.upper = k_i, lower, upper
    self.values = {band: float(min(max(values[band], lower), upper)) for band, _ in NIDEC_BRAKE_BANDS}

  def at(self, v_ego: float) -> float:
    return sum(w * self.values[band] for band, w in nidec_band_weights(NIDEC_BRAKE_BANDS, v_ego).items())

  def update(self, error: float, v_ego: float, dt: float) -> None:
    for band, w in nidec_band_weights(NIDEC_BRAKE_BANDS, v_ego).items():
      if w > 0.0:
        self.values[band] = min(max(self.values[band] + w * self.k_i * error * dt, self.lower), self.upper)


class NidecBrakeGain(NidecBandedIntegrator):
  """Speed-banded integral brake gain: the old single nidec_brake_pid integrator, one per speed node.

  The decel the brake delivers per unit of command depends on speed. MDX 3G, 573 s of steady
  openpilot braking on routes 3792d010590cb83a/00000279, /00000283, /0000028c and /0000028f, with
  grade removed: 1.04 m/s2 per nominal m/s2 below 1 m/s, 0.84 at 2-3.5, 0.71 at 5-7.5, 0.60 above
  15, on top of a coast decel (the PCM is at PCM_SPEED 0 whenever the brake is on) that grows from
  about zero below 2 m/s to 0.6-0.7 m/s2 above 5. The gain that makes delivered equal commanded was
  1.2 below 1 m/s, 1.0 at 1-2, 0.8-0.95 at 2-7.5, 1.25 at 7.5-10, 1.6 at 10-15 and 2.7 at 15-20,
  while the single gain sat at 1.05-1.5 everywhere and could not go below 1. The remainder went to
  nidec_pid, which ran at its +0.2 limit at 2-5 m/s and at -0.36 (median) at 15-20 m/s while
  braking, and carried that offset into the gas command after each release.

  Each node integrates the same error as before in proportion to its hat weight at the speed the
  error belongs to, so the total learning rate is unchanged. The value is the factor; the gain is
  1 + factor.
  """

  def __init__(self, factors: dict[str, float]):
    super().__init__(factors, NIDEC_BRAKE_GAIN_KI, NIDEC_BRAKE_GAIN_MIN, NIDEC_BRAKE_GAIN_MAX)


class NidecBrakeCoast(NidecBandedIntegrator):
  """Speed-banded coast decel (m/s2), subtracted from the brake request.

  With the brake request up the gas is off and the car already slows by itself (fuel cut, regen,
  drag). That was modeled by the wind term, one fixed curve times the gas side's windfactor: 0.20
  m/s2 at 5 m/s, 0.65 at 12, 1.5 at 25 (windfactor 2.96). The same MDX 3G braking as above measures
  0.3 at 2-3.5 m/s, 0.5-0.6 from 3.5 to 15 and 0.7 above, and coasting with no brake at all agrees
  (0.5 at 10-15 m/s, 0.55 at 15-20, 0.7 above 20). So too much brake was asked for at 2-8 m/s and
  too little on the highway, where a 0.5 m/s2 request sent no brake at all. A gain cannot express
  that: at 3.5-7.5 m/s light braking needed a gain of 0.1-0.2 and heavier braking 0.9-1.1.

  Nodes seed from the wind term at their speed, so the first drive starts from today's braking.
  """

  def __init__(self, decels: dict[str, float]):
    super().__init__(decels, NIDEC_BRAKE_COAST_KI, NIDEC_BRAKE_COAST_MIN, NIDEC_BRAKE_COAST_MAX)


def nidec_brake_floor(brake_request: float, wind_brake: float) -> float:
  """Normalized brake the learners may not go under: the request less the fixed wind term.

  This is the brake of the code before the banded gain and coast decel, with its gain at the
  minimum of 1.0 (apply_brake = brake_last - wind_brake). The coast decel replaced the wind term
  with a learned value, which at 3-8 m/s is larger than the wind term (0.37-0.49 m/s2 learned
  against 0.07-0.40 with the windfactor at 3.0), so there the learned brake could be less than
  that code would send.
  """
  return min(max(brake_request - wind_brake, 0.0), 1.0)


def nidec_brake_guard(coast_brake: float, brake_scale: float, brake_floor: float) -> tuple[float, bool]:
  """Hold gain * (request - coast decel) at or above the floor.

  coast_brake is the normalized brake left after the coast decel, brake_scale the gain. Returns
  the brake to hand to the gain (so that gain * brake is never under the floor) and whether the
  floor is what set it. While it does, the learners may not move further the way that weakens
  the brake (see nidec_brake_gain_error, nidec_brake_coast_error): the floor would hide the
  error that brings them back.
  """
  if coast_brake * brake_scale < brake_floor:
    return brake_floor / brake_scale, True
  return coast_brake, False


def nidec_brake_gain_error(error: float, brake_applied: float, no_weaken: bool) -> float:
  """This frame's input to the brake gain: the brake-side error weighted by the brake applied.

  With no_weaken the gain may rise, not fall: the brake is held up by the floor (see
  nidec_brake_guard), or the frame is from low speed (see nidec_brake_low_speed).
  """
  gain_error = -error * brake_applied
  return max(gain_error, 0.0) if no_weaken else gain_error


# Below this speed (m/s) the brake is not released and the brake learners do not learn a weaker
# brake (see nidec_brake_low_speed)
NIDEC_BRAKE_LOW_SPEED = 2.0


def nidec_brake_low_speed(v_ego: float) -> bool:
  """Whether the speed is low enough that a reading of zero, or of a hard decel, may be false.

  Honda wheel speeds snap to zero below about 0.3 m/s with the car still rolling, and the step
  reads as a hard decel. MDX 3G, route 3792d010590cb83a/000002b7 at 382.7 s: 0.36 m/s snapped to
  zero, aEgo read -2.1 m/s2, the brake came down from 29 counts to 10 and the car rolled on. When
  the speed read again 0.6 s later the brake went from 14 to 114 counts in 0.3 s.
  """
  return v_ego < NIDEC_BRAKE_LOW_SPEED


def nidec_brake_no_release(brake: float, last: float, v_ego: float, plan_accel: float) -> float:
  """Normalized wire brake that does not come down at low speed until the plan asks to go.

  brake is this frame's wire brake, last the one sent before it, plan_accel the planner's accel
  (actuators.accel). Below NIDEC_BRAKE_LOW_SPEED the brake only rises or holds while the plan is
  not positive; a positive plan releases it as before.
  """
  if nidec_brake_low_speed(v_ego) and plan_accel <= 0.0:
    return max(brake, last)
  return brake


# Stopping state: normalized brake that keeps a stopped car stopped on the level: upstream's
# creep brake at standstill (compute_gb_honda_nidec creep_brake_value)
NIDEC_STOPPING_HOLD_BRAKE = 0.15
# Stopping state: m/s2 per second the brake may rise, as nominal decel (the old stoppingDecelRate)
NIDEC_STOPPING_BRAKE_RATE = 0.1
# and up to the hold (the planner's own stopping ramp is 1.0)
NIDEC_STOPPING_HOLD_RATE = 1.0


def nidec_stopping_hold(hill_accel: float) -> float:
  """Normalized brake on the wire that keeps a stopped car stopped: creep plus a downhill grade.

  hill_accel is the grade term of the brake request (sin(pitch) * g, negative downhill).
  """
  return NIDEC_STOPPING_HOLD_BRAKE + max(-hill_accel, 0.0) / NIDEC_BRAKE_ACCEL_SCALE


def nidec_stopping_brake(request: float, last: float, hold: float, dt: float) -> float:
  """Rate limit on the normalized wire brake in the stopping state.

  The planner's stopping ramp is held to NIDEC_STOPPING_BRAKE_RATE so the car is not pulled up
  short. That is also all the brake had to finish the stop with: the wheel speeds read zero from
  0.3 m/s down, the state begins there, and the brake it begins with is whatever the easing plan
  left. MDX 3G, routes 3792d010590cb83a/00000279 to /000002b4, 42 entries: with less than 0.25
  m/s2 of nominal brake beyond the grade the car kept rolling on creep and the speed came back
  0.2-1.4 s later 9 times out of 15 (2b4 t=859: 17 counts, t=1038: 14), with more than 0.25
  once in 27 (median 0.5). So up to the hold the brake may rise at NIDEC_STOPPING_HOLD_RATE.
  """
  step = dt / NIDEC_BRAKE_ACCEL_SCALE
  allowed = max(last + NIDEC_STOPPING_BRAKE_RATE * step, min(last + NIDEC_STOPPING_HOLD_RATE * step, hold))
  return min(request, allowed)


# m/s of raw wheel speed below which the sensors are not reading (MDX 3G: zero below 0.28-0.38)
NIDEC_WHEEL_SPEED_MIN = 0.1
# s of continuous reading before aEgo is a measurement again
NIDEC_ACCEL_SETTLE_TIME = 0.5

# standing on an uphill: brake for the grade with this margin, reached at this rate (nominal m/s2 per second)
NIDEC_UPHILL_HOLD_MARGIN = 1.25
NIDEC_UPHILL_HOLD_RATE = 2.0


def nidec_uphill_hold(brake: float, last: float, hill_accel: float, dt: float, share: float = 1.0) -> float:
  """Normalized wire brake that keeps a car stopped on an uphill from rolling back.

  The brake request has the grade taken off it, which is right while the car rolls forward and the
  hill helps it slow. Once it stands the same grade pulls it backwards, and after a gentle stop the
  request left over is less than the grade. hill_accel is sin(pitch) * g, positive uphill. share is how much of
  the hold to ask for: it starts just before the car stands, for the brake to be there when it does.
  """
  hold = share * min(NIDEC_UPHILL_HOLD_MARGIN * max(hill_accel, 0.0) / NIDEC_BRAKE_ACCEL_SCALE, 1.0)
  return max(brake, min(last + NIDEC_UPHILL_HOLD_RATE * dt / NIDEC_BRAKE_ACCEL_SCALE, hold))


# The brake hydraulics ring when the pressure builds. Fitted on public 2016-18 Civic drives (BRAKE_PRESSURE against
# COMPUTER_BRAKE, moving, driver's foot off): 0.04 s of delay, then a second order at 11 rad/s with a damping ratio of
# 0.25, so a step up overshoots by about 40% half a second later and sags back. Coming down it is damped better (0.44).
NIDEC_BRAKE_RING_HALF_PERIOD = 0.29  # s
NIDEC_BRAKE_SHAPE_NOW = 0.7  # share of a change sent at once, the rest half a ring later: the two rings cancel
# normalized brake: a request that came up by more than this within half a ring is firm braking, and the holdback fades out
NIDEC_BRAKE_SHAPE_FIRM_RISE = (0.15, 0.35)
NIDEC_BRAKE_SHAPE_DELAY = (1.0 - NIDEC_BRAKE_SHAPE_NOW) * NIDEC_BRAKE_RING_HALF_PERIOD  # s, on average


class NidecBrakeShaper:
  """Two-step input shaper on the normalized brake request, against the ringing above.

  Firm braking is not held back (see NIDEC_BRAKE_SHAPE_FIRM_RISE), and a full release is not delayed.
  """

  def __init__(self, dt: float):
    self.past = DelayLine(NIDEC_BRAKE_RING_HALF_PERIOD, dt)

  def update(self, brake: float) -> float:
    if brake <= 0.0:
      self.past.reset(0.0)
      return 0.0
    change = brake - self.past.push(brake)
    later = (1.0 - NIDEC_BRAKE_SHAPE_NOW) * _interp(change, *NIDEC_BRAKE_SHAPE_FIRM_RISE, 1.0, 0.0)
    return brake - later * change


# After a brake tap. Any brake shuts the PCM's throttle within 0.1 s and it opens again from zero, so even a 2 count tap
# costs 1-2 s of pull. That can't be prevented, only made shorter. 54 openings on public 2016-18 Civic drives:
#   PCM_SPEED lead 0-1 m/s, no PCM_GAS: 20 CAR_GAS counts/s;  2-3 m/s, 41: 33 counts/s;  3-5 m/s, 125: 43 counts/s
# so a light brake comes off when the plan is about to go (NidecTapRelease), and a stronger command opens the throttle
# until it is where the plan needs it (NidecReopen). Leaving light requests to the coasting car instead was no use
# behind a lead car: the car takes ~1 s to start coasting, and the brake then came later and harder.
NIDEC_TAP_DECEL = 0.6  # m/s2: a request, now or in the plan until the PCM answers, above this is not a tap
NIDEC_TAP_GO_ACCEL = 0.1  # m/s2: a plan to be at this when the PCM answers takes the brake off now
NIDEC_TAP_DOWNHILL = -0.15  # m/s2 of grade: steeper downhill the car doesn't stay slow without the brake


class NidecTapRelease:
  """Takes a light brake off in time for the throttle to be open when the plan goes again."""

  def __init__(self):
    self.released = False

  def update(self, brake: float, braking: bool, v_ego: float, plan: list[float] | None) -> float:
    """brake is the normalized request, braking whether it was let through last time, plan the planned accel from now
    to when the PCM answers, None without a live plan."""
    if brake <= 0.0 or plan is None or nidec_brake_low_speed(v_ego) or \
       max(brake * NIDEC_BRAKE_ACCEL_SCALE, -min(plan)) >= NIDEC_TAP_DECEL:
      self.released = False
    else:
      # once off it stays off until the plan no longer goes
      self.released = plan[-1] >= (0.0 if self.released else NIDEC_TAP_GO_ACCEL) and (braking or self.released)
    return 0.0 if self.released else brake


NIDEC_REOPEN_LEAD = 3.5  # m/s, and the PCM_GAS below: the strongest command with data behind it
NIDEC_REOPEN_GAS = 125
NIDEC_REOPEN_S = 1.0  # at most
NIDEC_REOPEN_SHARE = 0.7  # of the needed throttle: what is under way when the command drops does the rest
NIDEC_REOPEN_MIN_ACCEL = 0.0  # m/s2: waits for the plan to want this
# CAR_GAS that holds an accel on the flat: fitted on steady driving on the same drives
NIDEC_THROTTLE_BP = [6.5, 10.0, 14.0, 19.0, 26.0]
NIDEC_THROTTLE_COAST = [0.23, 0.35, 0.27, 0.19, 0.17]  # m/s2
NIDEC_THROTTLE_SLOPE = [0.0250, 0.0212, 0.0193, 0.0116, 0.0059]  # m/s2 per count


def nidec_throttle_needed(accel: float, v_ego: float) -> float:
  """CAR_GAS counts for accel (m/s2, hill included)."""
  coast = np.interp(v_ego, NIDEC_THROTTLE_BP, NIDEC_THROTTLE_COAST)
  return float(max(accel + coast, 0.0) / np.interp(v_ego, NIDEC_THROTTLE_BP, NIDEC_THROTTLE_SLOPE))


class NidecReopen:
  """Whether to send the stronger command after a brake release while rolling."""

  def __init__(self, dt: float):
    self.dt = dt
    self.left = 0.0

  def start(self):
    self.left = NIDEC_REOPEN_S

  def update(self, accel: float, v_ego: float, car_gas: float) -> bool:
    """accel is what the gas side is asked for, hill included."""
    if self.left <= 0.0 or accel < NIDEC_REOPEN_MIN_ACCEL:
      return False  # still waiting for the plan to go, or done
    self.left -= self.dt
    if car_gas >= NIDEC_REOPEN_SHARE * nidec_throttle_needed(accel, v_ego):
      self.left = 0.0
    return self.left > 0.0


# Catching up after a start. The car answers the gas ~1.1 s late, so when the plan goes, from a stop or after a brake, the
# car is behind it by that much accel before it moves at all, and a request equal to the plan never makes that up. What it
# will be behind when the gas sent now arrives is known already, so the request is raised by that much and comes back
# down before the car is there: the speed the gas under way will add is counted as made.
NIDEC_CATCHUP_DELAY_S = 1.1  # from the gas command to the car's accel
NIDEC_CATCHUP_TIME = 1.0  # s: make it up in this time
NIDEC_CATCHUP_MAX = 0.6  # m/s2 on top of the plan
NIDEC_CATCHUP_SHARE = 1.0  # and no more than this share of the plan
NIDEC_CATCHUP_BACK = 0.5  # m/s2 off the plan when the car will be ahead
NIDEC_CATCHUP_FORGET = 0.7  # s: the live plan partly makes up for the lag by itself
NIDEC_CATCHUP_S = 6.0  # at most


class NidecCatchUp:
  """Extra accel (m/s2) for the gas side after a start, to make up for the time the car takes to answer.

  It works out the speed the car will have once the gas already sent has arrived, next to the speed the plan wants by
  then: more gas when the car will be behind, less when it will be ahead."""

  def __init__(self, dt: float):
    self.dt = dt
    self.asked = deque([0.0] * round(NIDEC_CATCHUP_DELAY_S / dt), maxlen=round(NIDEC_CATCHUP_DELAY_S / dt))
    self.stop()

  def stop(self) -> None:
    self.left = 0.0
    self.push = 0.0

  def start(self, v_ego: float) -> None:
    self.left = NIDEC_CATCHUP_S
    self.v_plan = v_ego
    self.asked.extend([0.0] * len(self.asked))  # the throttle is shut: nothing is under way

  def update(self, v_ego: float, asked: float, plan_now: float, plan_ahead: float, plan_dv: float) -> float:
    """asked is the last accel the gas side was asked for, plan_now and plan_ahead are the planned accel now and when
    the gas sent now arrives, plan_dv the speed the plan adds in between."""
    if self.left <= 0.0:
      return 0.0
    self.left -= self.dt
    self.asked.append(max(asked, 0.0))
    self.v_plan += plan_now * self.dt
    self.v_plan += (v_ego - self.v_plan) * self.dt / NIDEC_CATCHUP_FORGET
    behind = self.v_plan + plan_dv - (v_ego + sum(self.asked) * self.dt)
    self.push = min(max(behind / NIDEC_CATCHUP_TIME, -NIDEC_CATCHUP_BACK), NIDEC_CATCHUP_MAX, NIDEC_CATCHUP_SHARE * max(plan_ahead, 0.0))
    return self.push


# Soft landing: the last few km/h of a stop. The wire brake is capped at BASE + SLOPE * speed (nominal m/s2), so the
# decel eases off as the car stops instead of ending in a jolt. At 0.3 m/s, where the wheel speeds stop reading, that is
# the stopping hold.
NIDEC_SOFT_STOP_BASE = 0.55
NIDEC_SOFT_STOP_SLOPE = 0.6  # nominal m/s2 per m/s
NIDEC_SOFT_STOP_SPEED = 3.0  # m/s
NIDEC_SOFT_STOP_MIN_BRAKE = 0.05  # normalized: an uphill does most of the slowing, but keep some brake on
# a plan that asks for firm braking gets it: the cap fades out between these (m/s2; the stopping ramp ends at 2.0)
NIDEC_SOFT_STOP_FIRM_DECEL = (2.2, 3.0)
# but not at walking pace, fading out between these speeds (m/s): a car stopping a few cm long makes the plan spike, and
# from there the cap costs ~0.3 m at most
NIDEC_SOFT_STOP_FIRM_SPEED = (1.5, 2.5)
NIDEC_SOFT_STOP_RELEASE_RATE = 3.0  # nominal m/s2 per second, the brake coming down to the cap
NIDEC_SOFT_STOP_STILL_RATE = 0.3  # and coming up while the wheel speeds read zero
NIDEC_SOFT_STOP_ROLL_RATE = 1.5  # and if they read again before the plan is to go
# speeds (m/s) between which an uphill hold builds up at the end of a stop
NIDEC_SOFT_STOP_HOLD_SPEED = (0.4, 0.9)
# still rolling after this long (s) on the cap: it comes up at this rate (nominal m/s2 per second) until the car stops
NIDEC_SOFT_STOP_MAX_TIME = 2.0
NIDEC_SOFT_STOP_OVERTIME_RATE = 0.5
# s the brake learners stay off after the cap let go: the car still answers the capped brake
NIDEC_SOFT_STOP_LEARN_DELAY = 0.3


class NidecSoftStop:
  """Caps the normalized wire brake at the end of a stop.

  Near a stop the planner asks for more and more decel over the last half meter and the brake answered it in full: in
  the Civic sim 21% -> 43% in the last 1.2 s, the car slowing at 1.0 m/s2 and then 2.2 as it stopped.
  binding is whether the cap, not the request, sets the brake; learn_ok is off while the car answers a capped brake,
  so no learner makes up for it.
  stopped is set when the wheel speeds read zero and stays until the plan is to go: the brake does not come down in
  between. The wheel speeds have no sign, so a car rolling back on a hill looks like one that still has to stop gently.
  """

  def __init__(self, dt: float):
    self.dt = dt
    self.reset()

  def reset(self) -> None:
    self.binding = False
    self.stopped = False
    self.time = 0.0
    self.since = NIDEC_SOFT_STOP_LEARN_DELAY

  @property
  def learn_ok(self) -> bool:
    return self.since >= NIDEC_SOFT_STOP_LEARN_DELAY

  def hold_share(self, v_ego: float, stopping: bool) -> float:
    """How much of the uphill hold to ask for (see nidec_uphill_hold)."""
    if self.stopped:
      return 1.0
    return _interp(v_ego, *NIDEC_SOFT_STOP_HOLD_SPEED, 1.0, 0.0) if stopping else 0.0

  def update(self, brake: float, last: float, v_ego: float, speed_valid: bool, plan_accel: float, hill_accel: float) -> float:
    """brake is this frame's wire brake, last the one before it, hill_accel sin(pitch) * g (positive uphill)."""
    step = self.dt / NIDEC_BRAKE_ACCEL_SCALE
    self.stopped = plan_accel <= 0.0 and v_ego < NIDEC_SOFT_STOP_SPEED and (self.stopped or not speed_valid)
    if self.stopped:
      brake = max(brake, last)
    capped = brake
    if plan_accel <= 0.0 and v_ego < NIDEC_SOFT_STOP_SPEED:
      if not self.stopped:
        cap = (NIDEC_SOFT_STOP_BASE + NIDEC_SOFT_STOP_SLOPE * v_ego - hill_accel) / NIDEC_BRAKE_ACCEL_SCALE
        cap += max(self.time - NIDEC_SOFT_STOP_MAX_TIME, 0.0) * NIDEC_SOFT_STOP_OVERTIME_RATE / NIDEC_BRAKE_ACCEL_SCALE
        cap = max(cap, NIDEC_SOFT_STOP_MIN_BRAKE, last - NIDEC_SOFT_STOP_RELEASE_RATE * step)
      else:
        # hold, and only creep up from there
        rate = NIDEC_SOFT_STOP_ROLL_RATE if speed_valid else NIDEC_SOFT_STOP_STILL_RATE
        cap = max(last + rate * step, min(last + NIDEC_STOPPING_HOLD_RATE * step, nidec_stopping_hold(hill_accel)))
      firm = _interp(-plan_accel, *NIDEC_SOFT_STOP_FIRM_DECEL, 0.0, 1.0) * _interp(v_ego, *NIDEC_SOFT_STOP_FIRM_SPEED, 0.0, 1.0)
      capped = min(brake, cap + firm * max(brake - cap, 0.0))
    self.binding = capped < brake
    self.time = self.time + self.dt if self.binding else 0.0
    self.since = 0.0 if self.binding else min(self.since + self.dt, NIDEC_SOFT_STOP_LEARN_DELAY)
    return capped


class NidecAccelValid:
  """Whether aEgo is a measurement of the car this frame.

  The wheel speeds read zero below about 0.3 m/s, so the raw speed steps between 0 and 0.3 with
  the car still rolling and the speed filter turns each step into acceleration: +2.8 m/s2 (median
  of 24 on routes 3792d010590cb83a/000002b1 and /000002b4) 0.1 s after the speed reappears, back
  to the real value by 0.4 s, and -2.5 for 0.2 s when it drops out. nidec_pid integrated those:
  /000002b4 t=860.5, creeping under a 20-count hold with the plan at -0.08, the reappearing speed
  read +2.2 and the brake went 21 -> 152 counts in 0.3 s; /000002b1 t=163.1 44 -> 91; and each
  drop-out pushed the integrator up, taking brake off at the moment of stopping.
  """

  def __init__(self, dt: float):
    self.dt = dt
    self.reading_time = 0.0

  def update(self, v_ego_raw: float) -> bool:
    self.reading_time = min(self.reading_time + self.dt, NIDEC_ACCEL_SETTLE_TIME) if v_ego_raw >= NIDEC_WHEEL_SPEED_MIN else 0.0
    return self.reading_time >= NIDEC_ACCEL_SETTLE_TIME


def nidec_brake_coast_error(error: float, brake_applied: float, brake_requested: bool, gas_off_time: float, no_weaken: bool = False) -> float:
  """The part of this frame's brake-side error (commanded minus delivered accel) that teaches the coast decel.

  brake_applied is the normalized brake that was on the wire, brake_requested whether a request
  was up before the coast decel came off it, gas_off_time how long (s) the gas wire has been at
  zero.
  Nothing counts until the gas has been off for NIDEC_BRAKE_COAST_GAS_OFF_MIN: until then the
  engine is still running down and the car decelerates less than it will coasting, which reads as
  a coast decel that is too high. On route 3792d010590cb83a/000002b1 those frames were the largest
  push on the estimate above 10 m/s (24 s of them against 2 s of settled coasting), it sat at
  0.3-0.4 m/s2 where the car coasts at 0.5-0.7, and every gas overshoot then drew a 1.5 s brake
  dab (7 applications a minute at 10-21 m/s against 2-4 before the coast decel was learned).
  With brake on the wire, light braking counts in full and fades to nothing at
  NIDEC_BRAKE_COAST_LEARN_MAX_BRAKE.
  With the request swallowed whole the car is answering with its coast decel alone. Too little
  decel there counts in full: without it a coast decel learned too high could never come back
  down (no brake, no error). Too much decel does not count: there is no brake left to take off,
  so the estimate would only run to its limit.
  With no_weaken the coast decel may fall, not rise: the brake is held up by the floor (see
  nidec_brake_guard), or the frame is from low speed (see nidec_brake_low_speed).
  """
  if (not brake_requested) or gas_off_time < NIDEC_BRAKE_COAST_GAS_OFF_MIN:
    return 0.0
  if brake_applied <= 0.0:
    return min(error, 0.0)
  coast_error = error * min(max(1.0 - brake_applied / NIDEC_BRAKE_COAST_LEARN_MAX_BRAKE, 0.0), 1.0)
  return min(coast_error, 0.0) if no_weaken else coast_error


class DelayLine:
  """Fixed transport delay: push() returns the value pushed delay seconds earlier.

  Used to compare the measured acceleration with the command that produced it. The brake answers a
  command CP.longitudinalActuatorDelay late, so an error taken against the current command is the
  actuator's dead time, not a tracking error: MDX 3G route 3792d010590cb83a/00000250--7f4c16cef3 at
  13:03:22 ET, plan step -0.1 -> -2.2 m/s2, aEgo still 0 for the first 0.2 s, and nidec_pid
  integrated that to -0.44 m/s2 of extra brake that then took a second to unwind (aEgo -2.6
  against a -2.1 plan); -0.84 on the 13:04:30 stop of the same drive.
  """

  def __init__(self, delay: float, dt: float, initial=0.0):
    self.frames = max(0, int(round(delay / dt)))
    self.buf = deque([initial] * (self.frames + 1), maxlen=self.frames + 1)

  def push(self, value):
    self.buf.append(value)
    return self.buf[0]

  def reset(self, value):
    for _ in range(self.frames + 1):
      self.buf.append(value)
