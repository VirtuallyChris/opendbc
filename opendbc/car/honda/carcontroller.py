import numpy as np

from opendbc.can import CANPacker
from opendbc.car import Bus, DT_CTRL, rate_limit, make_tester_present_msg, structs
from opendbc.car.honda import hondacan
from opendbc.car.honda.nidec_long import NidecLongController
from opendbc.car.honda.values import CAR, CruiseButtons, HONDA_BOSCH, HONDA_BOSCH_CANFD, HONDA_BOSCH_RADARLESS, \
                                     HONDA_BOSCH_TJA_CONTROL, CarControllerParams, HondaSafetyFlags, NidecAngleParams, NidecSteerLimits
from opendbc.car.interfaces import CarControllerBase
from opendbc.car.lateral import apply_driver_steer_torque_limits, apply_steer_angle_limits_vm, get_max_angle_delta_vm, get_max_angle_vm
from opendbc.car.vehicle_model import VehicleModel

VisualAlert = structs.CarControl.HUDControl.VisualAlert
LongCtrlState = structs.CarControl.Actuators.LongControlState


def process_hud_alert(hud_alert):
  alert_fcw = False
  alert_steer_required = False

  # Make sure FCW is prioritized over steering required
  # TODO: implement separate available LDW alert
  if hud_alert == VisualAlert.fcw:
    alert_fcw = True
  elif hud_alert in (VisualAlert.steerRequired, VisualAlert.ldw):
    alert_steer_required = True

  return alert_fcw, alert_steer_required


class NidecAngleSteer:
  """Target angle for an EPS that closes the loop itself (civic-nidec-eps v6)"""
  def __init__(self, CP):
    self.VM = VehicleModel(CP)  # CarParams values, the ones the safety limits use
    self.apply_angle_last = 0.0
    self.steering = False
    self.override = False
    self.override_frames = 0
    self.released_frames = 0

  def update_override(self, driver_torque: float) -> bool:
    self.override_frames = self.override_frames + 1 if abs(driver_torque) > NidecAngleParams.DRIVER_OVERRIDE else 0
    self.released_frames = self.released_frames + 1 if abs(driver_torque) < NidecAngleParams.DRIVER_RELEASED else 0
    if self.override_frames >= NidecAngleParams.DRIVER_OVERRIDE_FRAMES:
      self.override = True
    elif self.released_frames >= NidecAngleParams.DRIVER_RELEASED_FRAMES:
      self.override = False
    return self.override

  def update(self, CC, CS) -> tuple[bool, int]:
    """(steer, target angle in CAN units)"""
    # Like Tesla's EPS, let go when the driver takes over and pick up from wherever the wheel is once they let go
    override = self.update_override(CS.out.steeringTorque)
    lat_active = CC.latActive and CS.eps_angle_active and not override
    v_ego_raw = max(CS.out.vEgoRaw, 1)
    if not self.steering or CS.steer_resync:
      # start from where the wheel is. In a turn harder than the limits allow, wait for the driver to come out of it
      self.apply_angle_last = float(np.clip(CS.out.steeringAngleDeg, -NidecAngleParams.ANGLE_LIMITS.STEER_ANGLE_MAX,
                                            NidecAngleParams.ANGLE_LIMITS.STEER_ANGLE_MAX))
      lat_active = lat_active and abs(self.apply_angle_last) <= get_max_angle_vm(v_ego_raw, self.VM, NidecAngleParams)
    self.steering = lat_active

    apply_angle = apply_steer_angle_limits_vm(CC.actuators.steeringAngleDeg, self.apply_angle_last, v_ego_raw,
                                              CS.out.steeringAngleDeg, lat_active, NidecAngleParams, self.VM)
    if lat_active:
      # the lateral accel limit moves with speed, don't jump along with it
      max_delta = min(get_max_angle_delta_vm(v_ego_raw, self.VM, NidecAngleParams), NidecAngleParams.ANGLE_LIMITS.MAX_ANGLE_RATE)
      apply_angle = rate_limit(apply_angle, self.apply_angle_last, -max_delta, max_delta)
    self.apply_angle_last = float(apply_angle)
    CS.angle_mode_requested_frames += 1
    # STEER_ANGLE is 0.1 deg and positive when steering right
    return lat_active, round(-10 * self.apply_angle_last) if lat_active else 0


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP):
    super().__init__(dbc_names, CP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.params = CarControllerParams(CP)
    self.CAN = hondacan.CanBus(CP)
    self.tja_control = CP.carFingerprint in HONDA_BOSCH_TJA_CONTROL
    self.nidec_steer_limits = bool(CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.NIDEC_STEER_LIMITS)
    self.apply_torque_last = 0
    self.angle_steer = NidecAngleSteer(CP) if CP.safetyConfigs[-1].safetyParam & HondaSafetyFlags.NIDEC_ANGLE else None
    self.nidec_long = NidecLongController(CP, self.params) if CP.carFingerprint not in HONDA_BOSCH else None
    self.stopping_counter = 0

    self.accel = 0.0
    self.speed = 0.0
    self.gas = 0.0
    self.brake = 0.0
    self.last_torque = 0.0

  def update(self, CC, CS, now_nanos):
    actuators = CC.actuators
    hud_control = CC.hudControl
    hud_v_cruise = hud_control.setSpeed / CS.v_cruise_factor if hud_control.speedVisible else 255
    pcm_cancel_cmd = CC.cruiseControl.cancel

    accel = actuators.accel if CC.longActive else 0.0

    # *** rate limit steer ***
    limited_torque = rate_limit(actuators.torque, self.last_torque, -self.params.STEER_DELTA_DOWN * DT_CTRL,
                                self.params.STEER_DELTA_UP * DT_CTRL)
    self.last_torque = limited_torque

    # vehicle hud display, wait for one update from 10Hz 0x304 msg
    alert_fcw, alert_steer_required = process_hud_alert(hud_control.visualAlert)

    # **** process the car messages ****

    # steer torque is converted back to CAN reference (positive when steering right)
    apply_torque = int(np.interp(-limited_torque * self.params.STEER_MAX,
                                 self.params.STEER_LOOKUP_BP, self.params.STEER_LOOKUP_V))

    # mirror the safety limits for modified EPS firmware, so commands are never blocked
    if self.nidec_steer_limits:
      steer_max = round(float(np.interp(CS.out.vEgo, *NidecSteerLimits.STEER_MAX_LOOKUP)))
      if CS.steer_resync:
        self.apply_torque_last = 0
      # driver torque in CAN reference (positive when steering right)
      apply_torque = apply_driver_steer_torque_limits(apply_torque, self.apply_torque_last, -CS.out.steeringTorque,
                                                      NidecSteerLimits, steer_max)
    if not CC.latActive:
      apply_torque = 0
    self.apply_torque_last = apply_torque

    # Send CAN commands
    can_sends = []

    # tester present - w/ no response (keeps radar disabled)
    if self.CP.carFingerprint in (HONDA_BOSCH - HONDA_BOSCH_RADARLESS) and self.CP.openpilotLongitudinalControl:
      if self.frame % 10 == 0:
        can_sends.append(make_tester_present_msg(0x18DAB0F1, 1, suppress_response=True))

    # Send steering command.
    if self.angle_steer is not None:
      steer_active, apply_angle = self.angle_steer.update(CC, CS)
      can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_angle, steer_active, self.tja_control, angle_mode=True))
    else:
      can_sends.append(hondacan.create_steering_control(self.packer, self.CAN, apply_torque, CC.latActive, self.tja_control))

    # Nidec longitudinal: PCM_SPEED/PCM_GAS for ACC_HUD and the brake command (see nidec_long.py)
    pcm_speed, pcm_gas, brake_cmd = 0.0, 0, None
    if self.nidec_long is not None:
      # carstate uses these to bridge the wheel speed sensors' snap to zero while stopping
      CS.long_active = bool(CC.longActive)
      CS.plan_accel = float(actuators.accel)
      send_brake = self.CP.openpilotLongitudinalControl and self.frame % 2 == 0
      pcm_speed, pcm_gas, brake_cmd = self.nidec_long.update(CC, CS, self.frame, send_brake)

    if not self.CP.openpilotLongitudinalControl:
      if self.frame % 2 == 0 and self.CP.carFingerprint not in HONDA_BOSCH_RADARLESS | HONDA_BOSCH_CANFD:
        can_sends.append(hondacan.create_bosch_supplemental_1(self.packer, self.CAN))
      # If using stock ACC, spam cancel command to kill gas when OP disengages.
      if pcm_cancel_cmd:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.CANCEL, self.CP.carFingerprint))
      elif CC.cruiseControl.resume:
        can_sends.append(hondacan.spam_buttons_command(self.packer, self.CAN, CruiseButtons.RES_ACCEL, self.CP.carFingerprint))

    else:
      # Send gas and brake commands.
      if self.frame % 2 == 0:
        if self.CP.carFingerprint in HONDA_BOSCH:
          self.accel = float(np.clip(accel, self.params.BOSCH_ACCEL_MIN, self.params.BOSCH_ACCEL_MAX))
          self.gas = float(np.interp(accel, self.params.BOSCH_GAS_LOOKUP_BP, self.params.BOSCH_GAS_LOOKUP_V))

          stopping = actuators.longControlState == LongCtrlState.stopping
          self.stopping_counter = self.stopping_counter + 1 if stopping else 0
          can_sends.extend(hondacan.create_acc_commands(self.packer, self.CAN, CC.enabled, CC.longActive, self.accel, self.gas,
                                                        self.stopping_counter, self.CP.carFingerprint))
        elif brake_cmd is not None:
          apply_brake, pump_on, pcm_override = brake_cmd
          can_sends.append(hondacan.create_brake_command(self.packer, self.CAN, apply_brake, pump_on,
                                                         pcm_override, pcm_cancel_cmd, alert_fcw,
                                                         self.CP.carFingerprint, CS.stock_brake))
          self.brake = apply_brake / self.params.NIDEC_BRAKE_MAX

    # Send dashboard UI commands.
    if self.frame % 10 == 0:
      if self.CP.openpilotLongitudinalControl:
        # On Nidec, this also controls longitudinal positive acceleration
        speed_control = self.nidec_long is not None and self.nidec_long.launch_active
        can_sends.append(hondacan.create_acc_hud(self.packer, self.CAN.pt, self.CP, CC.enabled, pcm_speed, pcm_gas,
                                                 hud_control, hud_v_cruise, CS.is_metric, CS.acc_hud, speed_control))

      steering_available = CS.out.cruiseState.available and CS.out.vEgo > self.CP.minSteerSpeed
      reduced_steering = CS.out.steeringPressed
      can_sends.extend(hondacan.create_lkas_hud(self.packer, self.CAN.lkas, self.CP, hud_control, CC.latActive,
                                                steering_available, reduced_steering, alert_steer_required, CS.lkas_hud))

      if self.CP.openpilotLongitudinalControl:
        # TODO: combining with create_acc_hud block above will change message order and will need replay logs regenerated
        if self.CP.carFingerprint in (HONDA_BOSCH - HONDA_BOSCH_RADARLESS):
          can_sends.append(hondacan.create_radar_hud(self.packer, self.CAN.pt))
        if self.CP.carFingerprint == CAR.HONDA_CIVIC_BOSCH:
          can_sends.append(hondacan.create_legacy_brake_command(self.packer, self.CAN.pt))
        if self.nidec_long is not None:
          self.speed = pcm_speed
          self.gas = pcm_gas / self.params.NIDEC_GAS_MAX
          self.accel = float(self.nidec_long.accel)

    new_actuators = actuators.as_builder()
    new_actuators.speed = self.speed
    new_actuators.accel = self.accel
    new_actuators.gas = self.gas
    new_actuators.brake = self.brake
    new_actuators.torque = self.last_torque
    new_actuators.torqueOutputCan = apply_torque
    if self.angle_steer is not None:
      new_actuators.steeringAngleDeg = self.angle_steer.apply_angle_last

    self.frame += 1
    return new_actuators, can_sends
