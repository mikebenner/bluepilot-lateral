"""BluePilot's own lateral (classic/, bp-dev's): its tables and its startup bits."""
from typing import NamedTuple  # small typed records

from ...car import structs  # openpilot's message types
from ...car.lateral import AngleSteeringLimits  # the record type for a curvature rate-limit table
from .. import host_types  # the host contract types
from ..params.manifest import PER_FRAME_KEYS, startup_value  # the per-frame setting keys, and the "setting at car start" reader
from ..core.values_ext import FordSafetyFlagsSP  # the startup safety bits


# Geometry-table index for the steering-angle curvature measurement, packed into
# the startup safety bits 1-4 when STEER_ANGLE_CURVATURE is set. Must match the
# ford_pinion_geometry table in bluepilot_lateral/safety/classic/ford.h row for row.
# Index 0 is reserved as invalid: the firmware treats flag-set-but-no-index as feature
# off, so a half-configured param can never select the wrong geometry silently.
# Platforms with no row are in FORD_NO_PINION_PLATFORMS. Indices stay aligned with the C table.
# BluePilot: the per-platform tables key on the platform name (CP.carFingerprint), not the CAR enum,
# so a row for a platform some host lacks never breaks import there; it just never matches.
# FORD_HOST_ONLY_PLATFORMS lists the names with rows here that upstream opendbc's CAR doesn't have; any
# name a host's CAR lacks must be on it (tests/test_classic_platform_tables.py).
# platform names that exist only on some hosts
FORD_HOST_ONLY_PLATFORMS: frozenset[str] = frozenset({
  "FORD_EDGE_MK2",     # StarPilot
  "FORD_MONDEO_MK5",   # BP7, StarPilot
  "FORD_TRANSIT_MK5",  # StarPilot
  # BluePilot's Ford car code (BluePilotDev/opendbc bp-full)
  "FORD_BRONCO_SPORT_MK1_5", "FORD_EXPEDITION_MK5_5", "FORD_EXPLORER_MK6_5", "FORD_F_150_MK14_5", "FORD_F_SUPER_DUTY_MK5",
  "FORD_MAVERICK_MK1_5", "FORD_MUSTANG_MACH_E_MK1_5", "FORD_MUSTANG_MK7", "FORD_TRANSIT_MK4_5",
})
# No pinion geometry row, so no STEER_ANGLE_CURVATURE (the setting no-ops and the yaw source is kept):
# platforms that can't use the pinion-angle curvature measurement
FORD_NO_PINION_PLATFORMS: frozenset[str] = frozenset({
  # ALT_STEER_ANGLE: reads a RELATIVE pinion angle (SteeringPinion_Data_Alt + learned offset) and lacks the
  # absolute measurement this needs
  "FORD_EDGE_MK2",
  # LKA steering through Lane_Assist_Data1 alone: no BluePilot lateral at all
  "FORD_TRANSIT_MK5",
  # the 16-byte (TRON) Fords: their RX checks carry no 8-byte pinion message, so the panda drops the pinion bits there
  # (modes/ford.h ford_init) and the curvature is measured on the yaw rate
  "FORD_BRONCO_SPORT_MK1_5",
  "FORD_EXPEDITION_MK5_5",
  "FORD_EXPLORER_MK6_5",
  "FORD_F_150_MK14_5",
  "FORD_F_SUPER_DUTY_MK5",
  "FORD_MAVERICK_MK1_5",
  "FORD_MUSTANG_MACH_E_MK1_5",
  "FORD_MUSTANG_MK7",
  "FORD_TRANSIT_MK4_5",
})

FORD_PINION_GEOMETRY_SHIFT = FordSafetyFlagsSP.PINION_GEOMETRY_SHIFT  # bit position of the geometry index (bit 1)
# platform -> geometry index sent to the panda (must match the C table in safety/classic/ford.h)
FORD_PINION_GEOMETRY_INDEX = {
  "FORD_BRONCO_SPORT_MK1": 1,
  "FORD_ESCAPE_MK4": 2,
  "FORD_ESCAPE_MK4_5": 3,
  "FORD_EXPEDITION_MK4": 4,
  "FORD_EXPLORER_MK6": 5,
  "FORD_FOCUS_MK4": 6,
  "FORD_F_150_LIGHTNING_MK1": 7,
  "FORD_F_150_MK14": 8,
  "FORD_MAVERICK_MK1": 9,
  "FORD_MONDEO_MK5": 10,
  "FORD_MUSTANG_MACH_E_MK1": 11,
  "FORD_RANGER_MK2": 12,
}


# classic's startup bits: bit 5, plus the pinion measurement bits if that setting is on
def classic_safety_param(CP: structs.CarParams, params_dict: dict[str, str]) -> int:
  """The startup safety bits for BluePilot's own lateral on this car (bp-dev's layout: FordSafetyFlagsSP bits 0-5),
  from the startup settings. core/values_ext.ford_safety_param calls it for a Ford that BluePilot's lateral steers:
  "Disable BP Lateral Control" off, and no firmware row for the module (or "Database Tuning" off)."""
  # BluePilot 4-signal lateral: tell the panda to run the BP checks. Read once here, at init;
  # the carcontroller sends 4-signal messages only when this bit is set. Changing the setting
  # while driving does not change the panda: the setting takes full effect at the next init.
  # Same property as openpilot longitudinal.
  bits = FordSafetyFlagsSP.BP_LATERAL  # always: bit 5 (run classic's panda check)

  # Steering-angle curvature measurement (bad-yaw-sensor workaround): the STEER_ANGLE_CURVATURE flag +
  # the platform geometry-table index; the control side mirrors the same flag
  # (controller.InputTracker.get_current_curvature). Platforms without a geometry row silently
  # keep stock yaw behavior -- the toggle no-ops rather than half-configuring.
  if startup_value(params_dict, "FordPrefSteerAngleCurvature"):  # "Steer Angle Curvature" setting on at car start...
    geometry_index = FORD_PINION_GEOMETRY_INDEX.get(CP.carFingerprint)  # ...this platform's geometry index (if any)
    if geometry_index is not None:  # ...it has one...
      bits |= FordSafetyFlagsSP.STEER_ANGLE_CURVATURE | (geometry_index << FORD_PINION_GEOMETRY_SHIFT)  # ...set bit 0 and put the index in bits 1-4
  return bits  # hand back the bits


# Pinion geometry wheelbase (m) where BluePilot deliberately differs from CarSpecs. Used by both the
# C table (ford_pinion_geometry in bluepilot_lateral/safety/classic/ford.h) and the Python pinion path
# (controller.pinion_vehicle_model), so the two layers convert pinion angle the same way.
# FORD_F_150_MK14: the trucks with lane centering come in 3.68 and 3.99 m wheelbases and nothing on
# the car tells them apart; the average keeps either within about 4% (#21).
# platform -> wheelbase used for the pinion measurement, m
FORD_PINION_WHEELBASE = {
  "FORD_F_150_MK14": 3.84,  # average of the 3.68 m and 3.99 m F-150 wheelbases
}

# Pinion geometry rows (slip factor, steer ratio, wheelbase m) fitted to drive data, where CarSpecs is not this
# vehicle's geometry. The C table row (ford_pinion_geometry in bluepilot_lateral/safety/classic/ford.h) holds these values and
# the geometry test checks it against them instead of CarSpecs. The Python pinion path measures with the same row
# (controller.InputTracker.get_current_curvature), keeping its own angle offset and roll: the learned steer
# ratio it would otherwise use moves with the kind of driving on a vehicle the model does not fit.
# FORD_EXPEDITION_MK4: CarSpecs carries the F-150's 3.69 m wheelbase and 17.0 steer ratio, which read curvature high on
# a standard-wheelbase (3.112 m) Expedition. The row is steer ratio x wheelbase 65.7 m and slip factor -0.000684.
# Provisional: fitted on one standard-wheelbase truck, not checked on the Expedition MAX; the fit and its checks are
# in BluePilotDev/bluepilot-lateral#52.
FORD_PINION_FITTED_GEOMETRY = {
  "FORD_EXPEDITION_MK4": (-0.000684, 21.12, 3.112),
}

# With the pinion source on, the panda accepts a shadow curvature within this much of its own measurement
# (FORD_LIMITS(_, 150) in bluepilot_lateral/safety/classic/ford.h; 150 units of 2e-5 1/m). On a platform with a fitted row
# (above) the angle strategy keeps what it sends this far inside that band (controller.InputTracker.panda_band);
# on every other platform panda_band is None and neither mode does. The panda measures from the raw pinion
# angle through its fixed geometry row; the Python side adds the learned angle offset and roll. The two can differ by
# more than the 50 units between the Python clip (100) and the band, and a command at the edge of the Python clip then
# leaves the band and the panda drops the frame (#52).
# The panda checks against the minimum and maximum of its last six samples, which already covers a wheel that is
# moving. The margin is for the rest: rounding on both sides, the 0.1 deg pinion resolution (about 1 unit), speed
# sampled a few ms apart, and this frame's sample falling just outside those six. It does not cover a fast reversal;
# that frame is dropped, as it would be without this.
# Only the angle strategy does this. Curvature-primary mode clips around the same Python measurement with no such
# step, so with the pinion source any distance between the two measurements comes off its 50 units: on a platform with
# a fitted row (today the Expedition), use the pinion source with angle mode. Elsewhere the mode makes no difference to
# the band.
PINION_SHADOW_BAND = 0.003
PINION_SHADOW_BAND_MARGIN = 0.0004
# The panda checks the shadow curvature only above curvature_error_min_speed (10 m/s, safety/classic/ford.h) of its own wheel-speed
# reading; the guard starts 0.5 m/s below that, so a frame the panda reads just above 10 m/s while openpilot's speed is
# just below is still inside the band. Below it the command is the deviation clip's alone, as without the guard.
PANDA_BAND_MIN_SPEED = 9.5  # m/s


# BluePilot: Max curvature for steering command (m^-1), from DBC file limits
CURVATURE_MAX = 0.02  # curvature signal end of range, 1/m

# BluePilot: Curvature rate limits — 3-point breakpoints for smoother lateral control.
# Upstream opendbc uses 2-point ([5, 25]) with more conservative values.
# These allow higher rates at low speed for responsiveness, lower rates at mid-speed
# for comfort, and very low rates at highway speed for stability.
#
# Control (Python) uses stricter windup than unwind so OP stays inside panda when apply_std
# picks the wrong table vs ford_bp_curvature_cmd_checks. Safety firmware is looser than both: its
# up table is the control's down table, and its down table is 1% looser again — see
# bluepilot_lateral/safety/classic/ford.h FORD_LIMITS.
_BP_ANGLE_RATE_UP: tuple[list[float], list[float]] = ([5, 16, 25], [0.0025, 0.0012, 0.00008])  # speed (m/s) -> most curvature may grow per frame (1/m)
_BP_ANGLE_RATE_DOWN: tuple[list[float], list[float]] = ([5, 16, 25], [0.0025, 0.0014, 0.00018])  # speed (m/s) -> most curvature may shrink per frame (1/m)
# the limits record classic's rate limiter uses
BP_ANGLE_LIMITS = AngleSteeringLimits(
  0.02,  # Max curvature for steering command, m^-1
  _BP_ANGLE_RATE_UP,
  _BP_ANGLE_RATE_DOWN,
)
# Curvature mode's step while its last command is outside the window around the measured curvature (above 9 m/s), as after
# a restart from zero in a curve (engaging, the end of a reset, a refused frame): the down table both ways (#8). While its
# last command is outside its band around the measured curvature, the panda requires at least its relaxed step toward
# the band (bluepilot_lateral/safety/classic/lateral.h ford_bpc_curvature_rate_lookup_check): from zero on its down table,
# after that on its up table, which is the down table here. The up table here falls a unit or two short of both, and the
# panda then refuses every frame until the curve eases. Inside the window the panda requires no least step.
BP_RESTART_LIMITS = AngleSteeringLimits(BP_ANGLE_LIMITS.STEER_ANGLE_MAX, _BP_ANGLE_RATE_DOWN, _BP_ANGLE_RATE_DOWN)  # the down table both ways


# The model's prediction times, part of the host contract (host_types.py); the strategies read it from here.
MODEL_T_IDXS = host_types.MODEL_T_IDXS  # model time axis


# The per-frame settings a host publishes every frame (HOSTS.md; hosts import this name from here). The
# settings, their defaults and how they are read are in params/manifest.py.
BP_LATERAL_PARAMS = PER_FRAME_KEYS  # settings published every frame

# Lane change smoothing, both modes: speed breakpoints (m/s) and the low-speed factor
LANE_CHANGE_FACTOR_BP = (4.4, 40.23)  # lane-change factor speed points: 10 mph and 90 mph (m/s)
LANE_CHANGE_FACTOR_LOW = 0.95  # lane-change factor at low speed


# Angle mode's per-platform high-speed gain defaults (low curvature, high curvature); any other
# platform gets ANGLE_GAIN_CAN. Read by lateral_angle_ext.update_angle_params.
# CAN vehicles (Escape MK4, Bronco Sport, Explorer, Maverick, Edge)
ANGLE_GAIN_CAN = (1.00, 1.15)  # CAN cars: (high-speed gentle curve gain, high-speed sharp curve gain)
# CAN-FD body-on-frame trucks (F-150, Lightning, Ranger)
ANGLE_GAIN_CANFD_BOF = (0.95, 0.95)  # F-150 / Lightning / Ranger
# Expedition MK4: its own base, 1.5x the body-on-frame values, as BluePilot 7 has since
# BluePilotDev/bluepilot#220 (an owner had FordHighSpeedFactor_ang at its 1.5 ceiling and wanted more).
# Provisional there too; kept so a truck moving from BP7 steers the same with the same settings.
ANGLE_GAIN_EXPEDITION = (ANGLE_GAIN_CANFD_BOF[0] * 1.5, ANGLE_GAIN_CANFD_BOF[1] * 1.5)  # Expedition: 1.5 x the F-150's
# CAN-FD unibody SUVs (Mustang Mach-E, Escape MK4.5)
ANGLE_GAIN_CANFD_SUV = (1.00, 1.05)  # Mach-E / Escape 2023+

# which platforms get which gain pair
ANGLE_GAIN_CANFD_BOF_CARS = frozenset({
  "FORD_F_150_MK14",
  "FORD_F_150_LIGHTNING_MK1",
  "FORD_RANGER_MK2",
})
ANGLE_GAIN_EXPEDITION_CARS = frozenset({
  "FORD_EXPEDITION_MK4",
})

# A live switch out of angle mode waits until the path angle is this small, rad: a nearly straight road. Curvature mode ramps
# its curvature up in a third of a second and winds the path angle down over seconds, and the module steers on the sum:
# switched in a turn, the car would be asked for up to twice the curvature.
SWITCH_PATH_ANGLE_MAX = 0.03

# ---- angle mode at low speed, per platform ----
# Angle mode sizes the path angle as curvature x speed x gain. That is right where the steering module's answer to a path
# angle falls with speed. A 2023 Expedition's, measured with small angles, falls only above about 45 mph and is close to
# constant from there down to about 10 mph, so the command comes out too small as the car slows (issue #65: half the
# requested curvature at 20-30 mph).
#   floor: the speed used in that product is held up to this, m/s (0 = off). It fades out from 9 to 4.5 m/s.
#   plan_blend: the predicted path's share of the request up to 40 mph; it goes to the usual 0.50 by 55 mph. The predicted
#     path follows a car that turns too little, so it pulls the request down with it.
#   gentle_gain: the gain on gentle curves (radius over about 1400 m) up to 30 mph, where sharper ones get 1.30; it
#     goes to the usual high speed gain by 60 mph.
class AngleLowSpeed(NamedTuple):
  floor: float
  plan_blend: float
  gentle_gain: float

ANGLE_LOW_SPEED_DEFAULT = AngleLowSpeed(floor=0.0, plan_blend=0.50, gentle_gain=1.0)  # every other platform: unchanged
ANGLE_LOW_SPEED_EXPEDITION = AngleLowSpeed(floor=42.0 * 0.44704, plan_blend=0.0, gentle_gain=1.2)  # 2022-24 Expedition, measured on a 2023
ANGLE_GAIN_CANFD_SUV_CARS = frozenset({
  "FORD_MUSTANG_MACH_E_MK1",
  "FORD_ESCAPE_MK4_5",
})
