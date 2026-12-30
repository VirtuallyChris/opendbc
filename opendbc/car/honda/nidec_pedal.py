"""Gas through a comma pedal: a board in the wiring of the gas pedal that openpilot can press it with.

A Nidec PCM answers its cruise control about 1.1 s late and with a throttle of its own choosing. The gas pedal it answers after
0.3 s, with a 0.35 s lag. The numbers are from 4 h of a 2017 Civic EX (2.0, CVT) driven by foot: PEDAL_GAS against the car's
acceleration with the hills taken out (0.13 m/s2 rms error over all of it).

Pedal units are those of PEDAL_GAS in POWERTRAIN_DATA, 0 to 255 for the whole travel. On a Civic with a pedal in the public
commaCarSegments drives, GAS_SENSOR in the DBC's units reads the same as PEDAL_GAS to within 1.
"""
import numpy as np

from opendbc.car import rate_limit
from opendbc.car.crc import CRC8BODY, mk_crc8_fun

PEDAL_DELAY_S = 0.6  # until most of the change is there
PEDAL_SPEED_S = 0.25  # the car's speed this far ahead picks the pedal. With the whole delay it pulled 0.07 m/s2 too hard on average
PEDAL_MAX = 180.0  # of 255. The safety code stops at the same
PEDAL_RATE_UP = 150.0  # units/s, a quick foot. Coming off isn't limited
PEDAL_PRESSED = 492  # raw, the mean of the two sensors: the driver's foot. Must match the safety code
PEDAL_FAULT_FRAMES = 200  # at 100 Hz

SPEED_BP = [0.0, 1.0, 2.0, 3.5, 5.0, 8.0, 12.0, 17.0, 24.0, 34.0]  # m/s
PEDAL_BP = [0.0, 16.0, 24.0, 32.0, 40.0, 50.0, 60.0, 75.0, 100.0, 140.0, 180.0]
# m/s2 on the flat. Below 8 m/s from the wheel speeds (the accelerometer reads zero under 3 m/s), launches count more there.
# On drives the fit hasn't seen it's right to 0.17 m/s2 rms after a stop
PEDAL_ACCEL = np.array([
  [0.66, 0.22, -0.02, -0.37, -0.27, -0.17, -0.27, -0.29, -0.36, -0.52],
  [0.88, 0.62, 0.18, 0.00, 0.01, -0.07, -0.09, -0.16, -0.20, -0.27],
  [1.18, 0.98, 0.50, 0.34, 0.15, -0.02, -0.06, -0.13, -0.16, -0.22],
  [1.70, 1.62, 1.02, 0.81, 0.51, 0.15, 0.03, -0.08, -0.12, -0.17],
  [2.29, 2.31, 1.72, 1.27, 0.94, 0.42, 0.22, 0.04, -0.05, -0.12],
  [2.79, 2.86, 2.44, 1.96, 1.42, 0.82, 0.43, 0.20, 0.03, -0.06],
  [3.05, 3.12, 2.96, 2.60, 1.86, 1.19, 0.62, 0.33, 0.10, 0.00],
  [3.40, 3.42, 3.35, 3.08, 2.29, 1.68, 0.92, 0.51, 0.24, 0.08],
  [3.95, 3.95, 3.91, 3.63, 2.91, 2.26, 1.48, 0.85, 0.45, 0.20],
  [4.62, 4.62, 4.58, 4.53, 3.62, 2.90, 2.21, 1.60, 1.10, 0.60],
  [5.11, 5.10, 5.07, 5.03, 4.17, 3.40, 2.80, 2.20, 1.60, 1.00],
])


def pedal_coast(v_ego: float) -> float:
  """m/s2 without gas and brake on the flat."""
  return float(np.interp(v_ego, SPEED_BP, PEDAL_ACCEL[0]))


def pedal_for_accel(accel: float, v_ego: float) -> float:
  """Pedal units for accel (m/s2, hill included)."""
  accel_at = [np.interp(v_ego, SPEED_BP, row) for row in PEDAL_ACCEL]
  return float(np.interp(accel, accel_at, PEDAL_BP, left=0.0, right=PEDAL_MAX))


class NidecPedal:
  def __init__(self, dt: float):
    self.dt = dt
    self.gas = 0.0

  def update(self, accel: float, v_ego: float, allowed: bool) -> float:
    """Pedal units to send. accel is what the car should do when it answers, hill included."""
    if not allowed:
      self.gas = 0.0
      return 0.0
    v_then = v_ego + max(accel, 0.0) * PEDAL_SPEED_S  # the same pedal does less with every m/s
    target = pedal_for_accel(accel, v_then)
    # the first part of the travel does nothing at speed, so don't lose time on it
    start = max(self.gas, min(target, PEDAL_BP[1]))
    self.gas = float(rate_limit(target, start, -PEDAL_MAX, PEDAL_RATE_UP * self.dt))
    return self.gas


_crc8 = mk_crc8_fun(CRC8BODY, init_crc=0xFF)


def pedal_checksum(dat: bytes) -> int:
  return _crc8(bytes(dat[4::-1]))


def create_pedal_command(packer, bus: int, gas: float, idx: int):
  """All zeros without gas: the board then passes the driver's foot through, and that also clears its fault state."""
  values = {"COUNTER_PEDAL": idx & 0xF}
  if gas > 0.0:
    values |= {"ENABLE": 1, "GAS_COMMAND": gas, "GAS_COMMAND2": gas}
  dat = packer.make_can_msg("GAS_COMMAND", bus, values)[1]
  values["CHECKSUM_PEDAL"] = pedal_checksum(dat)
  return packer.make_can_msg("GAS_COMMAND", bus, values)
