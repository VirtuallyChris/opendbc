#ifndef SAFETY_MODES_HONDA_H
#define SAFETY_MODES_HONDA_H

#include "opendbc/safety/declarations.h"

// All common address checks except SCM_BUTTONS which isn't on one Nidec safety configuration
#define HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                      \
  {.msg = {{0x1A6, (pt_bus), 8, 25U, .max_counter = 3U, .ignore_quality_flag = true},                  /* SCM_BUTTONS */       \
           {0x296, (pt_bus), 4, 25U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }}},                                 \
  {.msg = {{0x158, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* ENGINE_DATA */      \
  {.msg = {{0x17C, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* POWERTRAIN_DATA */  \

#define HONDA_COMMON_RX_CHECKS(pt_bus)                                                                                                  \
  HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                        \
  {.msg = {{0x326, (pt_bus), 8, 10U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* SCM_FEEDBACK */  \

// Alternate brake message is used on some Honda Bosch, and Honda Bosch radarless (where PT bus is 0)
#define HONDA_ALT_BRAKE_ADDR_CHECK(pt_bus)                                                                                              \
  {.msg = {{0x1BE, (pt_bus), 3, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* BRAKE_MODULE */  \

// Driver torque, measured angle and a second speed for angle steering, which takes a modified EPS firmware
#define HONDA_NIDEC_ANGLE_RX_CHECKS                                                                                                     \
  {.msg = {{0x18F, 0, 7, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* STEER_STATUS */  \
  {.msg = {{0x14A, 0, 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* STEERING_SENSORS */  \
  {.msg = {{0x1D0, 0, 8, 50U, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* WHEEL_SPEEDS */  \

// Comma pedal: the driver's foot on the gas
#define HONDA_NIDEC_PEDAL_RX_CHECK                                                                                                      \
  {.msg = {{0x201, 0, 6, 50U, .max_counter = 15U, .ignore_checksum = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* GAS_SENSOR */  \

#define HONDA_BTN_MAIN 1U
#define HONDA_BTN_CANCEL 2U
#define HONDA_BTN_SET 3U
#define HONDA_BTN_RESUME 4U

static unsigned int honda_get_pt_bus(void) {
  return ((safety_setup.honda_hw == HONDA_BOSCH) && !safety_setup.honda_bosch_radarless && !safety_setup.honda_bosch_canfd) ? 1U : 0U;
}

static uint32_t honda_get_checksum(const CANPacket_t *msg) {
  uint32_t checksum_byte = GET_LEN(msg) - 1U;
  return (uint32_t)msg->data[checksum_byte] & 0xFU;
}

static uint32_t honda_compute_checksum(const CANPacket_t *msg) {
  int len = (int)GET_LEN(msg);
  uint8_t checksum = 0U;
  unsigned int addr = msg->addr;
  while (addr > 0U) {
    checksum += (uint8_t)(addr & 0xFU); addr >>= 4;
  }
  for (int j = 0; j < len; j++) {
    uint8_t byte = msg->data[j];
    checksum += (uint8_t)(byte & 0xFU) + (byte >> 4U);
    if (j == (len - 1)) {
      checksum -= (byte & 0xFU);  // remove checksum in message
    }
  }
  return (uint8_t)((8U - checksum) & 0xFU);
}

static uint8_t honda_get_counter(const CANPacket_t *msg) {
  uint8_t counter;
  if (msg->addr == 0x201U) {
    counter = msg->data[4] & 0xFU;  // comma pedal
  } else {
    uint32_t counter_byte = GET_LEN(msg) - 1U;
    counter = (msg->data[counter_byte] >> 4U) & 0x3U;
  }
  return counter;
}

static void honda_rx_hook(const CANPacket_t *msg) {
  // with a comma pedal the car's own cruise control stays off
  const bool pcm_cruise = ((safety_setup.honda_hw == HONDA_BOSCH) && !safety_setup.honda_bosch_long) ||
                          ((safety_setup.honda_hw == HONDA_NIDEC) && !safety_setup.honda_nidec_pedal);
  unsigned int pt_bus = honda_get_pt_bus();

  // sample speed
  if (msg->addr == 0x158U) {
    safety.vehicle_moving = (msg->data[0] | msg->data[1]) != 0U;
  }

  if (safety_setup.honda_nidec_angle && (msg->bus == pt_bus)) {
    // XMISSION_SPEED, 0.01 kph
    if (msg->addr == 0x158U) {
      const float speed = (float)GET_BYTES_BE(msg, 0, 2) * 0.01f * KPH_TO_MS;
      UPDATE_VEHICLE_SPEED(speed);
    }

    if (msg->addr == 0x18FU) {
      // positive right, like STEER_TORQUE
      update_sample(&safety.torque_driver, to_signed(GET_BYTES_BE(msg, 0, 2), 16));
      safety.honda_nidec_angle_active = GET_BIT(msg, 45U);
    }

    // STEER_ANGLE, 0.1 deg, same unit and sign as the target angle in STEER_TORQUE (positive right)
    if (msg->addr == 0x14AU) {
      update_sample(&safety.angle_meas, to_signed(GET_BYTES_BE(msg, 0, 2), 16));
    }

    // Disable controls if the transmission and wheel speeds are too far apart, the angle limits rely on speed
    if (msg->addr == 0x1D0U) {
      // four 15 bit wheel speeds, 0.01 kph
      const uint32_t fl = GET_BYTES_BE(msg, 0, 2) >> 1;
      const uint32_t fr = (GET_BYTES_BE(msg, 1, 3) >> 2) & 0x7FFFU;
      const uint32_t rl = (GET_BYTES_BE(msg, 3, 3) >> 3) & 0x7FFFU;
      const uint32_t rr = (GET_BYTES_BE(msg, 5, 3) >> 4) & 0x7FFFU;
      const uint32_t sum = fl + fr + rl + rr;
      speed_mismatch_check(((float)sum / 4.0f) * 0.01f * KPH_TO_MS);
    }
  }

  // check ACC main state
  // 0x326 for all Bosch and some Nidec, 0x1A6 for some Nidec
  if ((msg->addr == 0x326U) || (msg->addr == 0x1A6U)) {
    safety.acc_main_on = GET_BIT(msg, ((msg->addr == 0x326U) ? 28U : 47U));
    if (!safety.acc_main_on) {
      exit_controls();
    }
  }

  // enter controls when PCM enters cruise state
  if (pcm_cruise && (msg->addr == 0x17CU)) {
    const bool cruise_engaged = GET_BIT(msg, 38U);
    // engage on rising edge
    if (cruise_engaged && !safety.cruise_engaged_prev) {
      enter_controls();
    }

    // Since some Nidec cars can brake down to 0 after the PCM disengages,
    // we don't disengage when the PCM does.
    if (!cruise_engaged && (safety_setup.honda_hw != HONDA_NIDEC)) {
      exit_controls();
    }
    safety.cruise_engaged_prev = cruise_engaged;
  }

  // state machine to enter and exit controls for button enabling
  // 0x1A6 for the ILX, 0x296 for the Civic Touring
  if (msg_matches(msg, 0x1A6U, pt_bus) || msg_matches(msg, 0x296U, pt_bus)) {
    uint8_t button = (msg->data[0] & 0xE0U) >> 5;

    // enter controls on the falling edge of set or resume
    bool set = (button != HONDA_BTN_SET) && (safety.cruise_button_prev == HONDA_BTN_SET);
    bool res = (button != HONDA_BTN_RESUME) && (safety.cruise_button_prev == HONDA_BTN_RESUME);
    if (safety.acc_main_on && !pcm_cruise && (set || res)) {
      enter_controls();
    }

    // exit controls once main or cancel are pressed
    if ((button == HONDA_BTN_MAIN) || (button == HONDA_BTN_CANCEL)) {
      exit_controls();
    }
    safety.cruise_button_prev = button;
  }

  // user brake signal on 0x17C reports applied brake from computer brake on accord
  // and crv, which prevents the usual brake safety from working correctly. these
  // cars have a signal on 0x1BE which only detects user's brake being applied so
  // in these cases, this is used instead.
  // most hondas: 0x17C
  // accord, crv: 0x1BE
  if (safety_setup.honda_alt_brake_msg) {
    if (msg->addr == 0x1BEU) {
      safety.brake_pressed = GET_BIT(msg, 4U);
    }
  } else {
    if (msg->addr == 0x17CU) {
      // also if brake switch is 1 for two CAN frames, as brake pressed is delayed
      const bool brake_switch = GET_BIT(msg, 32U);
      safety.brake_pressed = (GET_BIT(msg, 53U)) || (brake_switch && safety.honda_brake_switch_prev);
      safety.honda_brake_switch_prev = brake_switch;
    }
  }

  if (safety_setup.honda_nidec_pedal) {
    // the gas pedal in 0x17C has openpilot's gas in it. Must match PEDAL_PRESSED in opendbc/car/honda/nidec_pedal.py
    const uint32_t HONDA_PEDAL_PRESSED = 492;
    if (msg_matches(msg, 0x201U, pt_bus)) {
      safety.gas_pressed = ((GET_BYTES_BE(msg, 0, 2) + GET_BYTES_BE(msg, 2, 2)) / 2U) > HONDA_PEDAL_PRESSED;
    }
  } else {
    if (msg->addr == 0x17CU) {
      safety.gas_pressed = msg->data[0] != 0U;
    }
  }

  if (msg_matches(msg, 0x1FAU, 2U)) {
    bool honda_stock_aeb = GET_BIT(msg, 29U);
    uint32_t honda_stock_brake = GET_BYTES_BE(msg, 0, 2) >> 6;

    // Forward AEB when stock braking is higher than openpilot braking
    // only stop forwarding when AEB event is over
    safety.honda_fwd_brake = honda_stock_aeb && (safety.honda_fwd_brake || (honda_stock_brake >= safety.honda_brake));
  }
}

// Angle steering, for modified EPS firmware only. The limits are Tesla's: lateral acceleration and jerk through a vehicle model
static bool honda_nidec_angle_cmd_checks(int desired_angle, bool steer_req) {
  // Must match NidecAngleParams in opendbc/car/honda/values.py
  const AngleSteeringLimits HONDA_NIDEC_ANGLE_LIMITS = {
    .max_angle = 3840,  // 384 deg, the EPS follows no further
    .angle_deg_to_can = 10.f,
    .frequency = 100U,
  };

  // HONDA_CIVIC
  const AngleSteeringParams HONDA_NIDEC_ANGLE_PARAMS = {
    .slip_factor = -0.000621215585825048f,  // calc_slip_factor(VM)
    .steer_ratio = 15.38f,
    .wheelbase = 2.7f,
  };

  // the vehicle model allows any rate at walking speed. 400 deg/s, openpilot stays below 300 and the EPS turns the wheel at 200
  const int MAX_ANGLE_DELTA = 40;
  // openpilot lets go of the wheel at 3000. From 3550 on the EPS counts an angle against the driver as a fault
  const int MAX_DRIVER_TORQUE = 3300;

  const int max_angle = HONDA_NIDEC_ANGLE_LIMITS.max_angle;
  bool violation = false;

  if (steer_req) {
    // an EPS that doesn't take angles would steer with that much torque
    const bool mode_violation = !safety.honda_nidec_angle_active;

    // the driver has taken over for all of the last samples
    const bool driver_violation = (safety.torque_driver.min > MAX_DRIVER_TORQUE) || (safety.torque_driver.max < -MAX_DRIVER_TORQUE);

    const bool angle_violation = safety_max_limit_check(desired_angle, max_angle, -max_angle);

    // 0 is sent while not steering, so start from where the wheel is, or was when openpilot last saw it
    if (!safety.honda_nidec_angle_steering) {
      const int start_angle = safety_clamp_int(desired_angle, safety.angle_meas.min, safety.angle_meas.max);
      // the wheel turns further than the EPS follows
      safety.desired_angle_last = safety_clamp_int(start_angle, -max_angle, max_angle);
    }
    const bool delta_violation = safety_max_limit_check(desired_angle, safety.desired_angle_last + MAX_ANGLE_DELTA,
                                                        safety.desired_angle_last - MAX_ANGLE_DELTA);

    const bool vm_violation = steer_angle_cmd_checks_vm(desired_angle, true, HONDA_NIDEC_ANGLE_LIMITS, HONDA_NIDEC_ANGLE_PARAMS);
    violation = mode_violation || driver_violation || angle_violation || delta_violation || vm_violation;
  } else {
    violation = desired_angle != 0;
  }

  safety.honda_nidec_angle_steering = steer_req && !violation;
  return violation;
}

static bool honda_tx_hook(const CANPacket_t *msg) {
  const LongitudinalLimits HONDA_BOSCH_LONG_LIMITS = {
    .max_accel = 200,   // accel is used for brakes
    .min_accel = -350,

    .max_gas = 2000,
    .inactive_gas = -30000,
  };

  const LongitudinalLimits HONDA_NIDEC_LONG_LIMITS = {
    .max_gas = 198,  // 0xc6
    .max_brake = 255,

    .inactive_speed = 0,
  };

  // comma pedal, raw values of its two sensors: 180 of the 255 units of the gas pedal. Must match PEDAL_MAX in
  // opendbc/car/honda/nidec_pedal.py. The second sensor reads twice the first
  const LongitudinalLimits HONDA_PEDAL_LIMITS_1 = {
    .max_gas = 1037,
  };
  const LongitudinalLimits HONDA_PEDAL_LIMITS_2 = {
    .max_gas = 2074,
  };

  bool tx = true;

  unsigned int bus_pt = honda_get_pt_bus();
  unsigned int bus_buttons = (safety_setup.honda_bosch_radarless) ? 2U : bus_pt;  // the camera controls ACC on radarless Bosch cars

  // ACC_HUD: safety check (nidec w/o pedal)
  if (msg_matches(msg, 0x30CU, bus_pt)) {
    uint32_t pcm_speed = GET_BYTES_BE(msg, 0, 2);
    int pcm_gas = (int)msg->data[2];

    const bool speed_violation = longitudinal_speed_checks((int)pcm_speed, HONDA_NIDEC_LONG_LIMITS);
    const bool gas_violation = longitudinal_gas_checks(pcm_gas, HONDA_NIDEC_LONG_LIMITS);
    // driver gas override while engaged: openpilot mirrors the driver's applied pedal on PCM_GAS (stock does
    // the same), so the PCM's pedal tracker doesn't unwind before the driver lets go. Still capped at max_gas.
    const bool gas_override_mirror = safety.controls_allowed && safety.gas_pressed_prev && (pcm_gas <= HONDA_NIDEC_LONG_LIMITS.max_gas);
    bool violation = speed_violation || gas_violation;
    if (violation && !gas_override_mirror) {
      tx = false;
    }
  }

  // GAS: safety check (comma pedal)
  if (msg_matches(msg, 0x200U, bus_pt)) {
    const bool violation_1 = longitudinal_gas_checks((int)GET_BYTES_BE(msg, 0, 2), HONDA_PEDAL_LIMITS_1);
    const bool violation_2 = longitudinal_gas_checks((int)GET_BYTES_BE(msg, 2, 2), HONDA_PEDAL_LIMITS_2);
    // no gas against the car's own emergency braking
    const bool violation_aeb = safety.honda_fwd_brake && ((GET_BYTES_BE(msg, 0, 2) != 0U) || (GET_BYTES_BE(msg, 2, 2) != 0U));
    if (violation_1 || violation_2 || violation_aeb) {
      tx = false;
    }
  }

  // BRAKE: safety check (nidec)
  if (msg_matches(msg, 0x1FAU, bus_pt)) {
    safety.honda_brake = GET_BYTES_BE(msg, 0, 2) >> 6;
    if (longitudinal_brake_checks((int)safety.honda_brake, HONDA_NIDEC_LONG_LIMITS)) {
      tx = false;
    }
    if (safety.honda_fwd_brake) {
      tx = false;
    }

    // AEB: block all actuation. stock AEB messages are forwarded from the camera instead
    bool aeb_req = GET_BIT(msg, 29U);  // AEB_REQ_1
    bool aeb_req_2 = (msg->data[3] & 0x7U) != 0U;  // AEB_REQ_2
    bool aeb_status = (msg->data[5] & 0x3U) != 0U;  // AEB_STATUS
    if (aeb_req || aeb_req_2 || aeb_status) {
      tx = false;
    }
  }

  // BRAKE/GAS: safety check (bosch)
  if (msg_matches(msg, 0x1DFU, bus_pt)) {
    int accel = to_signed(GET_BYTES_BE(msg, 3, 2) >> 5, 11);

    int gas = to_signed(GET_BYTES_BE(msg, 0, 2), 16);

    const bool accel_violation = longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);
    const bool gas_violation = longitudinal_gas_checks(gas, HONDA_BOSCH_LONG_LIMITS);

    // AEB: block all actuation
    const bool aeb_status = GET_BIT(msg, 33U);
    const bool aeb_prepare = GET_BIT(msg, 43U);
    const bool aeb_braking = GET_BIT(msg, 47U);
    bool violation = accel_violation || gas_violation || aeb_status || aeb_prepare || aeb_braking;
    if (violation) {
      tx = false;
    }
  }

  // ACCEL: safety check (radarless)
  if (msg_matches(msg, 0x1C8U, bus_pt)) {
    int accel = to_signed(GET_BYTES_BE(msg, 0, 2) >> 4, 12);

    const bool accel_violation = longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);

    // AEB: block all actuation
    const bool aeb_status = GET_BIT(msg, 33U);
    const bool aeb_prepare = GET_BIT(msg, 43U);
    const bool aeb_braking = GET_BIT(msg, 47U);
    bool violation = accel_violation || aeb_status || aeb_prepare || aeb_braking;
    if (violation) {
      tx = false;
    }
  }

  // STEER: safety check
  if ((msg->addr == 0xE4U) || (msg->addr == 0x194U)) {
    if (safety_setup.honda_nidec_angle && (msg->addr == 0xE4U)) {
      const int desired_angle = to_signed(GET_BYTES_BE(msg, 0, 2), 16);
      if (honda_nidec_angle_cmd_checks(desired_angle, GET_BIT(msg, 23U))) {
        tx = false;
      }
    } else {
      if (!safety.controls_allowed) {
        bool steer_applied = (msg->data[0] | msg->data[1]) != 0U;
        if (steer_applied) {
          tx = false;
        }
      }
    }

    // the bit that tells a modified EPS firmware to take the torque as an angle
    if ((safety_setup.honda_hw == HONDA_NIDEC) && (msg->addr == 0xE4U) && (GET_BIT(msg, 20U) != safety_setup.honda_nidec_angle)) {
      tx = false;
    }
  }

  // Bosch supplemental control check
  if (msg->addr == 0xE5U) {
    if ((GET_BYTES_64_LE(msg, 0, 8) & 0x00FFFFFFFFFFFFFFULL) != 0x0000000010800004ULL) {
      tx = false;
    }
  }

  // FORCE CANCEL: safety check only relevant when spamming the cancel button in Bosch HW
  // ensuring that only the cancel button press is sent (VAL 2) when controls are off.
  // This avoids unintended engagements while still allowing resume spam
  if (msg_matches(msg, 0x296U, bus_buttons) && !safety.controls_allowed) {
    if (((msg->data[0] >> 5) & 0x7U) != 2U) {
      tx = false;
    }
  }

  // Only tester present ("\x02\x3E\x80\x00\x00\x00\x00\x00") allowed on diagnostics address
  if (msg->addr == 0x18DAB0F1U) {
    if (GET_BYTES_64_LE(msg, 0, 8) != 0x0000000000803E02ULL) {
      tx = false;
    }
  }

  return tx;
}

static safety_config honda_nidec_init(uint16_t param) {
  // 0x1FA is dynamically forwarded based on stock AEB
  // 0xE4 is steering on all cars except CRV and RDX, 0x194 for CRV and RDX,
  // 0x1FA is brake control, 0x30C is acc hud, 0x33D is lkas hud
  static const CanMsg HONDA_N_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x194, 0, 4, .check_relay = true},
    {0x1FA, 0, 8, .check_relay = false},
    {0x30C, 0, 8, .check_relay = true},
    {0x33D, 0, 5, .check_relay = true},
  };

  // with a comma pedal
  static const CanMsg HONDA_N_PEDAL_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x194, 0, 4, .check_relay = true},
    {0x1FA, 0, 8, .check_relay = false},
    {0x30C, 0, 8, .check_relay = true},
    {0x33D, 0, 5, .check_relay = true},
    {0x200, 0, 6, .check_relay = false},
  };

  const uint16_t HONDA_PARAM_NIDEC_ALT = 4;
  const uint16_t HONDA_PARAM_NIDEC_ANGLE = 64;
  const uint16_t HONDA_PARAM_NIDEC_PEDAL = 128;

  safety_setup.honda_hw = HONDA_NIDEC;
  safety_setup.honda_alt_brake_msg = false;
  safety_setup.honda_bosch_long = false;
  safety_setup.honda_bosch_radarless = false;
  safety_setup.honda_bosch_canfd = false;

  safety_config ret;

  bool enable_nidec_alt = GET_FLAG(param, HONDA_PARAM_NIDEC_ALT);
  safety_setup.honda_nidec_angle = GET_FLAG(param, HONDA_PARAM_NIDEC_ANGLE) && !enable_nidec_alt;
  safety_setup.honda_nidec_pedal = GET_FLAG(param, HONDA_PARAM_NIDEC_PEDAL) && !enable_nidec_alt;

  if (enable_nidec_alt) {
    // For Nidecs with main on signal on an alternate msg (missing 0x326)
    static const RxCheck honda_nidec_alt_rx_checks[] = {
      HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_alt_rx_checks, ret);
  } else if (safety_setup.honda_nidec_angle && safety_setup.honda_nidec_pedal) {
    static const RxCheck honda_nidec_angle_pedal_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
      HONDA_NIDEC_ANGLE_RX_CHECKS
      HONDA_NIDEC_PEDAL_RX_CHECK
    };

    SET_RX_CHECKS(honda_nidec_angle_pedal_rx_checks, ret);
  } else if (safety_setup.honda_nidec_pedal) {
    static const RxCheck honda_nidec_pedal_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
      HONDA_NIDEC_PEDAL_RX_CHECK
    };

    SET_RX_CHECKS(honda_nidec_pedal_rx_checks, ret);
  } else if (safety_setup.honda_nidec_angle) {
    static const RxCheck honda_nidec_angle_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
      HONDA_NIDEC_ANGLE_RX_CHECKS
    };

    SET_RX_CHECKS(honda_nidec_angle_rx_checks, ret);
  } else {
    // Nidec includes BRAKE_COMMAND
    static const RxCheck honda_nidec_common_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_common_rx_checks, ret);
  }

  if (safety_setup.honda_nidec_pedal) {
    SET_TX_MSGS(HONDA_N_PEDAL_TX_MSGS, ret);
  } else {
    SET_TX_MSGS(HONDA_N_TX_MSGS, ret);
  }

  return ret;
}

static safety_config honda_bosch_init(uint16_t param) {
  // Bosch
  static const CanMsg HONDA_BOSCH_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0xE5, 0, 8, .check_relay = true},
    {0x296, 1, 4, .check_relay = false},
    {0x33D, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x33DA, 0, 5, .check_relay = true},
    {0x33DB, 0, 8, .check_relay = true},
  };

  // Bosch w/ gas and brakes
  static const CanMsg HONDA_BOSCH_LONG_TX_MSGS[] = {
    {0xE4, 1, 5, .check_relay = true},
    {0x1DF, 1, 8, .check_relay = true},
    {0x1EF, 1, 8, .check_relay = false},
    {0x1FA, 1, 8, .check_relay = false},
    {0x30C, 1, 8, .check_relay = false},
    {0x33D, 1, 5, .check_relay = true},
    {0x33D, 1, 8, .check_relay = true},
    {0x33DA, 1, 5, .check_relay = true},
    {0x33DB, 1, 8, .check_relay = true},
    {0x39F, 1, 8, .check_relay = false},
    {0x18DAB0F1, 1, 8, .check_relay = false},
  };

  // Bosch radarless
  static const CanMsg HONDA_RADARLESS_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 2, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  // Bosch radarless w/ gas and brakes
  static const CanMsg HONDA_RADARLESS_LONG_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x33D, 0, 8, .check_relay = true},
    {0x1C8, 0, 8, .check_relay = true},
    {0x30C, 0, 8, .check_relay = true},
  };

  static const CanMsg HONDA_CANFD_TX_MSGS[] = {
    {0xE4, 0, 5, .check_relay = true},
    {0x296, 0, 4, .check_relay = false},
    {0x33D, 0, 8, .check_relay = true},
  };

  const uint16_t HONDA_PARAM_ALT_BRAKE = 1;
  const uint16_t HONDA_PARAM_RADARLESS = 8;
  const uint16_t HONDA_PARAM_BOSCH_CANFD = 16;

  // Bosch radarless has the powertrain bus on bus 0
  static const RxCheck honda_bosch_pt0_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
  };

  static const RxCheck honda_bosch_pt0_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
    HONDA_ALT_BRAKE_ADDR_CHECK(0)
  };

  // Bosch has powertrain on bus 1, verified 0x1A6 does not exist
  static const RxCheck honda_bosch_pt1_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
  };

  static const RxCheck honda_bosch_pt1_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
  };

  safety_setup.honda_hw = HONDA_BOSCH;
  safety_setup.honda_nidec_angle = false;
  safety_setup.honda_nidec_pedal = false;
  safety_setup.honda_bosch_radarless = GET_FLAG(param, HONDA_PARAM_RADARLESS);
  safety_setup.honda_bosch_canfd = GET_FLAG(param, HONDA_PARAM_BOSCH_CANFD);
  // Checking for alternate brake override from safety parameter
  safety_setup.honda_alt_brake_msg = GET_FLAG(param, HONDA_PARAM_ALT_BRAKE);

  // radar disabled so allow gas/brakes
#ifdef ALLOW_DEBUG
  const uint16_t HONDA_PARAM_BOSCH_LONG = 2;
  safety_setup.honda_bosch_long = GET_FLAG(param, HONDA_PARAM_BOSCH_LONG);
#endif

  safety_config ret;
  if (safety_setup.honda_bosch_radarless || safety_setup.honda_bosch_canfd) {
    if (safety_setup.honda_alt_brake_msg) {
      SET_RX_CHECKS(honda_bosch_pt0_alt_brake_rx_checks, ret);
    } else {
      SET_RX_CHECKS(honda_bosch_pt0_rx_checks, ret);
    }
  } else {
   if (safety_setup.honda_alt_brake_msg) {
     SET_RX_CHECKS(honda_bosch_pt1_alt_brake_rx_checks, ret);
   } else {
     SET_RX_CHECKS(honda_bosch_pt1_rx_checks, ret);
   }
  }

  if (safety_setup.honda_bosch_radarless) {
    if (safety_setup.honda_bosch_long) {
      SET_TX_MSGS(HONDA_RADARLESS_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_RADARLESS_TX_MSGS, ret);
    }
  } else if (safety_setup.honda_bosch_canfd) {
    SET_TX_MSGS(HONDA_CANFD_TX_MSGS, ret);
  } else {
    if (safety_setup.honda_bosch_long) {
      SET_TX_MSGS(HONDA_BOSCH_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_BOSCH_TX_MSGS, ret);
    }
  }
  return ret;
}

static bool honda_nidec_fwd_hook(int bus_num, int addr) {
  bool block_msg = false;

  if (bus_num == 2) {
    // forwarded if stock AEB is active
    bool is_brake_msg = addr == 0x1FA;
    block_msg = is_brake_msg && !safety.honda_fwd_brake;
  }

  return block_msg;
}

static const safety_hooks honda_nidec_hooks = {
  .init = honda_nidec_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .fwd = honda_nidec_fwd_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

static const safety_hooks honda_bosch_hooks = {
  .init = honda_bosch_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

#endif  // SAFETY_MODES_HONDA_H
