"""
BluePilot's own Ford lateral (bp-dev's, BluePilotDev/bluepilot-lateral fc63ddac0): the controller layer/lateral.py
runs for a Ford that firmware control doesn't steer ("Database Tuning" off, or no row for its steering module).

Changes from bp-dev, each added with firmware control, none of them needing a module row:
  - the driver's own turn sends the inactive frame in curvature mode too, as angle mode and firmware control do: it
    resets the module's curvature filter (core/human_turn.py), where bp-dev's zeroed active frame did not;
  - lateral follows the panda: while the panda doesn't allow lateral control (a MADS exit there, such as a
    lagging safety message), the inactive frame, which it always takes, instead of frames it refuses;
  - the angle-mode bits ride on the host's own Lane_Assist_Data1 (lka_bits), which also gives Ford's own lane keeping
    back while openpilot isn't steering;
  - "Disable BP Lateral Control" is read at car init only (the host then runs comma's stock path for the drive).
  - the 2022-24 Expedition has its own angle-mode command at low speed (values.AngleLowSpeed); every other
    platform's is unchanged.

Holds the two strategies, LateralCurvExt and LateralAngleExt, with the inputs and state they
share, and does the strategy dispatch and message assembly. Lives above both strategy modules
(rather than inside either) so it can call into both without the circular import that would
result from one depending on the other.

The CarController owns apply_curvature_last, which the stock and BluePilot paths share: it is
passed into step_lateral and the result returned, so switching BluePilot lateral off mid-drive
continues from the last command, as before.
"""

# ---- plain-English guide ----
# "Classic" = bp-dev's BluePilot lateral (your bp-5.0 carcontroller logic, moved into these files). It runs whenever
# firmware control doesn't ("Database Tuning" off, or no database row). It has two strategies the user picks:
#   curvature mode (lateral_curv_ext.py)  - curvature primary, plus path offset, path angle and curvature rate (4
# signals)
#   angle mode     (lateral_angle_ext.py) - curvature held at 0, path angle carries the steering
# This file builds both, feeds them each frame, picks one, and packs its result into the CAN message.
# ---------------------------------
import math  # degrees/radians
from types import SimpleNamespace  # a simple "bag of attributes" object

from ...car import scale_rot_inertia_per_mass, scale_tire_stiffness_per_mass  # per-mass vehicle-model helpers
from ...car import ACCELERATION_DUE_TO_GRAVITY
from ...car.ford.values import CarControllerParams, FordFlags  # Ford's controller constants and car flags
from ...car.vehicle_model import VehicleModel  # openpilot's bicycle model (steering angle <-> curvature)
from ..can import fordcan_ext  # builds the CAN messages
from .lateral_angle_ext import LateralAngleExt  # angle-mode strategy
from .lateral_curv_ext import LateralCurvExt, PrimaryLateralControl  # curvature-mode strategy, and the enum that says which mode is selected
from ..params.param_store import ParamStore  # the settings as published by the host
from ..core.values_ext import FordSafetyFlagsSP  # the startup safety bits
from .values import (  # per-platform pinion geometry, the panda's pinion band and curvature mode's path angle range
  CURVATURE_MODE_PATH_ANGLE_MAX,
  FORD_PINION_FITTED_GEOMETRY, FORD_PINION_WHEELBASE, PANDA_BAND_MIN_SPEED, PINION_SHADOW_BAND, PINION_SHADOW_BAND_MARGIN,
)
from .human_turn import HumanTurnDetector  # classic's copy of the driver's-turn latch
from ..host_types import ClassicStatus, LateralInputs  # the status record for the UI, and the host's per-frame inputs
# wrappers that make the host inputs look like openpilot's modelV2 / liveParameters
from .lateral_inputs import ModelView, VehicleParamsView, lateral_inputs_complete


# build a vehicle model for turning steering (pinion) angle into curvature
def pinion_vehicle_model(CP):
  """Vehicle model for the pinion-angle curvature measurement: CarSpecs, except where BluePilot's
  pinion geometry uses another wheelbase (FORD_PINION_WHEELBASE, the same value as the C table),
  keeping the platform's weight split and tire model."""
  wheelbase = FORD_PINION_WHEELBASE.get(CP.carFingerprint)  # BluePilot's own wheelbase for this platform, if any
  if wheelbase is None:  # none: just use the car's normal parameters
    return VehicleModel(CP)  # (normal model)
  center_to_front = wheelbase * CP.centerToFront / CP.wheelbase  # keep the same front/rear weight split at the new wheelbase
  front, rear = scale_tire_stiffness_per_mass(wheelbase, center_to_front, CP.tireStiffnessFactor)  # tire cornering stiffness per kg
  inertia = scale_rot_inertia_per_mass(wheelbase)  # yaw inertia per kg
  # Both VehicleModel signatures: upstream's per-mass fields, and the mass-scaled ones an older host's
  # model reads, at unit mass (mass cancels out of the model, so the two are the same model).
  # build the model from those numbers (both old and new field names filled)
  return VehicleModel(SimpleNamespace(
    rotationalInertiaPerMass=inertia, wheelbase=wheelbase,
    centerToFront=center_to_front, steerRatio=CP.steerRatio,
    tireStiffnessFrontPerMass=front, tireStiffnessRearPerMass=rear,
    mass=1.0, rotationalInertia=inertia, tireStiffnessFront=front, tireStiffnessRear=rear, steerRatioRear=0.))


def fitted_pinion_curvature(geometry, steering_angle_rad: float, v: float, roll: float) -> float:
  """VehicleModel.calc_curvature with a fitted row's fixed slip factor, steer ratio and wheelbase in place of the
  learned vehicle model: curvature from the steering angle (already less its offset), plus roll compensation. Same
  sign as calc_curvature."""
  slip_factor, steer_ratio, wheelbase = geometry
  v2 = v * v
  roll_compensation = 0.0 if abs(slip_factor) < 1e-6 else ACCELERATION_DUE_TO_GRAVITY * roll / ((1.0 / slip_factor) - v2)
  return steering_angle_rad / (steer_ratio * wheelbase * (1.0 - slip_factor * v2)) + roll_compensation


# keeps the latest model and vehicle-parameter inputs, and measures the truck's current curvature
class InputTracker:
  """The model / vehicle-parameter inputs both strategies read, and the car's measured curvature.
  Owned by BluePilotLateral and updated once per frame from the host's LateralInputs, before either
  strategy runs."""

  def __init__(self, CP, safety_param: int):
    # Model / vehicle-parameter inputs arrive per frame from the host (see update)
    # the vehicle model
    self.VM = pinion_vehicle_model(CP)  # used only for the pinion-angle curvature measurement
    self.model = None  # latest driving-model output (None until the first good frame)
    self.lp = None  # latest liveParameters (steer ratio, stiffness, angle offset, roll)
    self.lateral_delay = 0.0  # latest learned steering delay, s

    # BluePilot: steering-angle curvature measurement (bad-yaw-sensor workaround).
    # Mirrors the STEER_ANGLE_CURVATURE flag the safety firmware reads from
    # current_safety_param_sp -- both layers must always agree, so this is init-time
    # state from the startup safety bits (core/values_ext.ford_safety_param), never a live settings read:
    # a live flip against stale firmware would fight the panda.
    # True when the startup bits say "measure curvature from the pinion angle"
    self.bp_pinion_curvature_enabled = bool(safety_param & FordSafetyFlagsSP.STEER_ANGLE_CURVATURE)
    # A platform whose pinion geometry is fitted to drive data measures with that row here too (get_current_curvature).
    self.fitted_geometry = FORD_PINION_FITTED_GEOMETRY.get(CP.carFingerprint)

    # The panda's own geometry row, for panda_band: the fitted row (the C table holds the same values), only with the
    # pinion source on. With the yaw source the panda measures exactly as get_current_curvature does, and there is
    # nothing to reconcile; a platform without a fitted row steers as without the guard.
    self.panda_geometry = self.fitted_geometry if self.bp_pinion_curvature_enabled else None

  # the truck's measured curvature right now (1/m, left positive)
  def get_current_curvature(self, CS):
    """Measured curvature of the car right now (OP sign convention).

    The single measurement source for every BluePilot lateral consumer: the deviation
    clip and the shadow curvature published to ford.h's angle-mode
    deviation check. The default source is the RCM yaw rate -- the same family stock
    ford.h derives its angle_meas from. The shadow value judged against that check must
    always come from the same measurement as the check's own reference, so route all
    reads through here.

    With the steering-angle curvature measurement enabled (FordPrefSteerAngleCurvature
    toggle -> FordSafetyFlagsSP.STEER_ANGLE_CURVATURE), the pinion angle via the vehicle
    model is used instead: some vehicles (e.g. a 2021 Explorer with a faulty RCM)
    broadcast implausible VehYaw_W_Actl (sign-inverted vs IMU and steering geometry)
    while its CAN quality flag still reads OK. The pinion angle (SteeringPinion_Data,
    PSCM) is an equivalent measurement, independently validated against the comma IMU
    (corr +0.99), and the panda safety angle_meas switches to the same source (see
    bluepilot_lateral/safety/ford.h) -- the layers always agree. angleOffsetDeg/roll come from
    liveParameters (paramsd, IMU-derived, not the car yaw sensor).

    A platform with a fitted pinion row (FORD_PINION_FITTED_GEOMETRY) uses that row's geometry here as well, with the
    same angle offset and roll, instead of the learned steer ratio and stiffness, which on such a vehicle move with the
    kind of driving. The offset and roll are then all that separate this measurement from the panda's.
    """
    if self.bp_pinion_curvature_enabled:
      angle_offset_deg = self.lp.angleOffsetDeg if self.lp is not None else 0.0
      roll = self.lp.roll if self.lp is not None else 0.0
      steering_angle_rad = math.radians(CS.out.steeringAngleDeg - angle_offset_deg)
      if self.fitted_geometry is not None:
        return -fitted_pinion_curvature(self.fitted_geometry, steering_angle_rad, CS.out.vEgoRaw, roll)
      return -self.VM.calc_curvature(steering_angle_rad, CS.out.vEgoRaw, roll)
    return -CS.out.yawRate / max(CS.out.vEgoRaw, 0.1)

  def get_panda_curvature(self, CS):
    """The curvature the panda measures right now (OP sign), by its own arithmetic: the raw pinion angle through its
    fixed geometry row, with no angle offset, roll or learned parameter (ford_bpc_rx_hook). None with the yaw source,
    where the panda's measurement is get_current_curvature's."""
    if self.panda_geometry is None:
      return None
    slip_factor, steer_ratio, wheelbase = self.panda_geometry
    v = max(CS.out.vEgoRaw, 0.1)
    return -math.radians(CS.out.steeringAngleDeg) / (steer_ratio * wheelbase * (1.0 - slip_factor * v * v))

  def panda_band(self, CS):
    """(low, high), OP sign: the range the panda will accept as shadow curvature right now, less the margin
    (values.PINION_SHADOW_BAND / _MARGIN). None with the yaw source."""
    center = self.get_panda_curvature(CS)
    if center is None:
      return None
    half = PINION_SHADOW_BAND - PINION_SHADOW_BAND_MARGIN
    return center - half, center + half

  def clip_command_to_panda_band(self, kappa: float, low: float, high: float, CS) -> float:
    """kappa, already inside the deviation window [low, high], moved into the part of that window the panda will also
    accept. It never leaves [low, high]: the panda's band only narrows the window, it does not replace it. Where the two
    do not overlap no command satisfies both; kappa is then returned as it came, and the panda is left to judge the
    frame as it would without this. With the yaw source, on a platform without a fitted row, and at or below
    PANDA_BAND_MIN_SPEED kappa is returned untouched.

    Only the angle strategy calls this. Curvature-primary mode clips around the same measurement without it (see
    PINION_SHADOW_BAND in values.py)."""
    band = self.panda_band(CS)
    if band is None or CS.out.vEgoRaw <= PANDA_BAND_MIN_SPEED:
      return kappa
    lo, hi = max(low, band[0]), min(high, band[1])
    if lo > hi:
      return kappa
    return min(max(kappa, lo), hi)

  def get_shadow_of_measurement(self, CS) -> float:
    """What angle mode publishes as shadow curvature while nothing is steered from it (inactive, driver override,
    pressed): the measured curvature, kept inside the panda's band so the value the panda has latched at
    the next enabled frame is one it accepts. get_current_curvature itself with the yaw source.

    The same limit as the command: where the deviation window around the measurement and the panda's band do not
    overlap, the measurement is published as it is. The two sides then disagree by more than this is meant to
    reconcile, and a pressed frame must not pass the panda's check on a value moved to meet it."""
    measured = self.get_current_curvature(CS)
    band = self.panda_band(CS)
    if band is None:
      return measured
    if measured - CarControllerParams.CURVATURE_ERROR > band[1] or measured + CarControllerParams.CURVATURE_ERROR < band[0]:
      return measured
    return min(max(measured, band[0]), band[1])

  # take this frame's inputs
  def update(self, li: LateralInputs):
    """Take this frame's model / vehicle-parameter inputs from the host and update the vehicle model.

    A frame is used only if it has the full modelV2 shape this code indexes into (33 path points,
    both inner lane lines, 3+ probs/stds); anything else is ignored and the previous inputs are
    kept, exactly as a stale SubMaster message was. That also makes fuzzed or partial inputs
    safe: the producer's valid flag is necessary but not trusted on its own."""
    if li.valid and lateral_inputs_complete(li):  # good, complete frame...
      self.model = ModelView(li)  # ...store the model output
      self.lp = VehicleParamsView(li)  # ...store the vehicle parameters
      self.lateral_delay = li.lateralDelay  # ...store the learned delay

    if self.lp is not None:  # once we have parameters...
      x = max(self.lp.stiffnessFactor, 0.1)  # ...tire stiffness factor (at least 0.1)
      sr = max(self.lp.steerRatio, 0.1)  # ...steer ratio (at least 0.1)
      self.VM.update_params(x, sr)  # ...update the vehicle model with them


# a wrapper around CarControl that reports latActive = False (used when the panda doesn't allow steering)
class _LateralOff:
  """CarControl as the strategies see it while the panda doesn't allow lateral control: latActive False, the rest as
  it is."""
  latActive = False  # always "not steering"

  def __init__(self, CC):  # keep the real CarControl inside
    self._CC = CC

  # every other field is passed through unchanged
  def __getattr__(self, name):
    return getattr(self._CC, name)


# values both strategies share (so switching modes mid-drive carries over)
class SharedLateralState:
  """The values both strategies read and write, so either mode sees what the other left, as when
  the strategies were mixins on one object. bp_curvature_deviation_limited is the BluePilot UI's
  deviation flag, from whichever mode ran."""

  def __init__(self):
    self.path_angle_last = 0.0  # last path angle sent, rad
    self.precision_type = 1  # 1=Precise, 0=Comfortable
    self.bp_curvature_deviation_limited = False  # True when the command was clipped to stay near measured curvature (UI flag)
    self.human_turn_detector = HumanTurnDetector()  # the driver's-turn latch


# ===== the classic controller object =====
class ClassicLateral:
  def __init__(self, CP, safety_param: int, packer, CAN):
    """safety_param: the startup safety bits the panda was given (core/values_ext.ford_safety_param); layer/lateral.py
    builds this only when they run BluePilot's own check (core/values_ext.classic_control)."""
    self.CP = CP  # car parameters
    self.frame = 0  # frame counter (for the CAN FD message counter)
    self.inputs = InputTracker(CP, safety_param)  # the inputs/measurement tracker
    self.shared = SharedLateralState()  # shared state
    self.curv = LateralCurvExt(self.inputs, self.shared)  # curvature-mode strategy
    self.angle = LateralAngleExt(CP, self.inputs, self.shared)  # angle-mode strategy
    self.packer = packer  # CAN packer
    self.CAN = CAN  # bus numbers

    self.lateral_uncertainty = 0.0  # from whichever strategy ran last, for status()
    self.human_turn_paused = False  # the inactive frame for the driver's own turn went out this frame, either mode
    self.lat_active = False  # the last steering frame asked to steer
    self.path_angle = 0.0  # the last steering frame's path angle, rad, the controller's sign
    self.panda_lateral_allowed = True  # every panda allows lateral control (LateralInputs.pandaLateralAllowed)

  # called every frame (100 Hz) before steering
  def update(self, inputs: LateralInputs, params: ParamStore, frame):
    """Every frame: take this frame's model / vehicle-parameter inputs and settings, both from the host
    (HOSTS.md)."""
    self.frame = frame  # remember the frame number
    self.inputs.update(inputs)  # take the host inputs
    self.panda_lateral_allowed = bool(inputs.pandaLateralAllowed)  # does the panda allow steering right now?
    was_angle_mode = self.angle_mode
    self.curv.update_lateral_params(params)  # read curvature-mode settings
    # Curvature mode takes over the path angle and winds it down slowly, and the panda refuses every curvature-mode frame
    # with more than its range. Switched in a turn, that was over a second without steering: angle mode keeps steering
    # until its path angle is inside the range (0 while not steering, so the switch then happens at once)
    if was_angle_mode and not self.angle_mode and abs(self.shared.path_angle_last) > CURVATURE_MODE_PATH_ANGLE_MAX:
      self.curv.primary_lateral_control = PrimaryLateralControl.angle
    self.angle.update_angle_params(params)  # read angle-mode settings

  # True while angle mode steers: the user selected it, or left it with a path angle curvature mode can't take over yet
  @property
  def angle_mode(self) -> bool:
    return self.curv.primary_lateral_control == PrimaryLateralControl.angle

  # called every steering frame (20 Hz)
  def step_lateral(self, CC, CS, actuators, apply_curvature_last):
    """At STEER_STEP: the steer message(s). Returns (can_sends, apply_curvature): the CarController
    keeps it and passes it back next time as apply_curvature_last."""
    # BluePilot: select the BP lateral strategy by primary control variable.
    #   angle     -> LateralAngleExt: kappa -> path_angle (c1), apply_curvature held at 0.
    #   curvature -> LateralCurvExt: full 4-signal curvature-primary (default).
    # Both return a LateralResult packed identically below.
    # Do not run the stock curvature limits here or overwrite apply_curvature_last before the
    # strategy runs. Panda rate-checks desired_curvature vs the last TX on the bus; that must match
    # the prior frame's lat.apply_curvature only (not an intermediate stock-limited value).
    # BluePilot: while the panda doesn't allow lateral control (a MADS exit such as a lagging safety message, or before
    # its own state has caught up with an engagement), the strategies run as if lateral were off: they send the inactive frame, which the
    # panda always takes (and the module keeps hearing from us), instead of frames it would refuse, and they ramp back
    # in from zero, as the panda's own last command is. Firmware control's request rule (core/request.py) and the stock
    # path under MADS do the same
    if CC.latActive and not self.panda_lateral_allowed:  # panda doesn't allow steering but openpilot wants to...
      CC = _LateralOff(CC)  # ...run the strategy as if not steering (it sends inactive frames and ramps back in later)
    angle_mode = self.angle_mode  # which mode is selected
    if angle_mode:  # angle mode:
      lat = self.angle.update_angle_strategy(CC, CS, actuators)  # ...run the angle strategy
    else:  # curvature mode:
      lat = self.curv.update(CC, CS, actuators, apply_curvature_last, self.CP)  # ...run the curvature strategy (it rate-limits from the last curvature)
    apply_curvature = float(lat.apply_curvature)  # the curvature it chose
    self.lateral_uncertainty = float(lat.lateralUncertainty)  # its uncertainty value, for the UI

    # BluePilot: the driver's own turn sends lateral inactive (mode 0) while it lasts, in both modes, so the PSCM
    # resets its curvature filter and releases cleanly instead of turning on after the driver straightens (and
    # stalling 2-3 s on re-engage, observed on Mach-E). Panda-clean: every classic check has a legitimate
    # !steer_control_enabled branch for the zeroed frames. On release, angle mode's path_angle ramps back from 0
    # through its soft ROC and curvature mode's command through its post-reset ramp (lateral_curv_ext.py).
    # bp-dev's curvature mode sent zeroed signals with the mode still active instead (core/human_turn.py).
    human_turn = self.angle.angle_human_turn_active if angle_mode else self.curv.human_turn  # is the driver's-turn latch on (from whichever mode ran)
    self.human_turn_paused = bool(CC.latActive and human_turn)  # flag for the UI: paused for the driver's turn
    # actually steer only if openpilot wants to, and no driver's turn
    lat_active = CC.latActive and not human_turn
    if not lat_active:  # not steering this frame:
      # the inactive frame carries nothing: the panda requires every signal at zero (ramp and precision are free)
      # zero every signal (the panda requires it on an inactive frame)
      lat = lat._replace(apply_curvature=0.0, path_offset=0.0, path_angle=0.0, curvature_rate=0.0)
      apply_curvature = 0.0  # and the curvature we report
    self.lat_active = bool(lat_active)  # remember whether we steered
    self.path_angle = float(lat.path_angle)  # remember the path angle sent

    can_sends = []  # the messages to send
    if self.CP.flags & FordFlags.CANFD:  # CAN FD truck:
      mode = 1 if lat_active else 0  # mode 1 = steer, 0 = inactive
      counter = (self.frame // CarControllerParams.STEER_STEP) % 0x10  # message counter 0-15, one count per steering frame
      # LateralMotionControl2: ramp, precision, then the four signals with the wire's sign (negated), and the counter
      can_sends.append(fordcan_ext.create_lat_ctl2_msg(
        self.packer, self.CAN, mode, lat.ramp_type, lat.precision_type,
        -lat.path_offset, -lat.path_angle, -lat.apply_curvature, -lat.curvature_rate, counter
      ))
    else:  # older CAN car:
      # LateralMotionControl: same, without the counter
      can_sends.append(fordcan_ext.create_lat_ctl_msg(
        self.packer, self.CAN, lat_active, lat.ramp_type, lat.precision_type,
        -lat.path_offset, -lat.path_angle, -lat.apply_curvature, -lat.curvature_rate
      ))
    return can_sends, apply_curvature  # send it, and hand back the curvature for next time

  # values for the BluePilot UI
  def status(self) -> ClassicStatus:
    """This frame's values for a BluePilot UI (HOSTS.md), as BP7 sets them on its car controller."""
    angle_mode = self.angle_mode  # which mode is on
    return ClassicStatus(
      lateralUncertainty=self.lateral_uncertainty,  # uncertainty
      angleRateLimited=bool(angle_mode and self.angle.bp_angle_rate_limited),  # angle rate was limited (angle mode only)
      curvatureRateLimited=bool(angle_mode and self.angle.bp_curvature_rate_limited),  # curvature rate was limited (angle mode only)
      curvatureDeviationLimited=bool(self.shared.bp_curvature_deviation_limited),  # clipped near measured curvature
      humanTurnLateralPaused=self.human_turn_paused,  # paused for the driver's turn
      stallBlipActive=False,  # the stall blip is gone (lateral_angle_ext.py); kept for the hosts' field
      primary_lateral_control=int(self.curv.primary_lateral_control),  # which mode: curvature or angle
    )

  # extra bits added to Lane_Assist_Data1 so the panda knows angle mode is engaged and what curvature it is aiming for
  def lka_bits(self) -> tuple[bool, float]:
    """The angle-mode bits for the host's own Lane_Assist_Data1 (can/fordcan_ext.with_angle_mode_bits): whether
    angle mode is engaged, and its shadow curvature in the wire's sign (Ford's: negated, matching the
    path_angle/apply_curvature wire convention the panda's angle_meas is calibrated against). The panda latches both
    from every frame it sends (safety/classic/ford.h ford_bpc_lka_tx)."""
    angle_mode_engaged = self.angle_mode  # angle mode on?
    shadow_curvature = -self.angle.bp_kappa_cmd if angle_mode_engaged else 0.0  # the target curvature, with the wire's sign; 0 when not in angle mode
    return angle_mode_engaged, shadow_curvature  # both, for the message
