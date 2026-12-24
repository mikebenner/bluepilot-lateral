"""
BluePilot: Ford CAN-FD path-angle–primary lateral control (developer).

Steering intent is c1 from κ → θ. Converts planner/model curvature into ``path_angle`` using
PSCM short lookahead d_ref and y ≈ ½κ x² ⇒ path_angle = ½ κ d_ref. Predicted curvature
(modelV2) is blended with ``actuators.curvature`` by ``high_speed_plan_blend`` (0 = planner only,
1 = model only).

**c0 (path_offset) is always zero on the wire, unconditionally.** An earlier port attempt piped
a small additive trim onto path_angle through the curv-mode ``LC_PID_controller``, but it never
actually tracked lane center correctly in this mode: path_angle here is a derived quantity
(``kappa_cmd * v_ego * curvature_factor``), so an additive trim in that domain has the wrong
(inverted) speed-dependence for a lane-centering nudge, and it bypassed every limiter this file
applies to ``kappa_cmd``. That attempt was removed; only the DBC-required zero c0 remains.

**Lane centering trim (``lane_center_trim.py``)** replaces it: a small correction applied to
``kappa_cmd`` itself (see ``LaneCenterTrim``), before the deviation clip / gain table / PSCM
clamp / soft ROC below -- so it inherits every one of those limiters automatically instead of
bypassing them. Blends toward lane-line center by confidence (same formula as
``lateral_curv_ext``'s ``path_offset``) and falls back to the model's own predicted path -- not
to zero -- when lines are missing/unreliable, so the user's left/right offset still applies on
center-stripe-only roads. Disabled during lane changes, user-tunable (enable, offset, authority, Lanefull)
via ``enable_lane_positioning_ang`` / ``custom_path_offset_ang`` / ``lane_centering_strength_ang`` /
``enable_lane_full_mode_ang`` (off: the lane lines are ignored and only the offset applies).

**Human-turn override**: while the driver manually turns (same sustained-press + angle criteria
as ``lateral_curv_ext``, via the shared ``HumanTurnDetector``), lateral is forced inactive (mode
0, all-zero signals) instead of winding path_angle into a stale command the PSCM has to reconcile
on release -- on the Mach-E's PSCM that reconciliation cost 2-3 s of dead time before control
resumed. Mode 0 is panda-clean by construction: every ford.h check has a legitimate
!steer_control_enabled branch. On release, path_angle ramps back in from zero through the soft
ROC below (no jump seed) -- generous at human-turn speeds, and admitted by ford.h's path_angle
ROC check (2% looser).
"""
# ---- plain-English guide ----
# Angle mode: curvature is held at 0 on the wire and PATH ANGLE carries the whole steering command.
# path angle = desired curvature x speed x a gain factor (the "curvature factor", tuned per platform and by the user).
# Around that core are several protections: clamp near measured curvature, PSCM-saturation hold, a soft rate limit,
# and the driver's-turn inactive frame.
# ---------------------------------
import numpy as np  # math on arrays
from numpy import clip, interp  # clamp and table interpolation

from ...car.lateral import apply_std_steer_angle_limits  # comma's curvature rate limiter (used here only to simulate a UI flag)
from ...car.ford.values import CarControllerParams  # Ford's controller constants
from .lateral_curv_ext import LateralResult  # the result record (shared with curvature mode)
from .lane_center_trim import LaneCenterTrim  # the lane-centering trim for angle mode
# per-platform gain pairs and the lists of cars each applies to
from .values import (
  ANGLE_GAIN_CAN, ANGLE_GAIN_CANFD_BOF, ANGLE_GAIN_CANFD_BOF_CARS, ANGLE_GAIN_CANFD_SUV, ANGLE_GAIN_CANFD_SUV_CARS,
  ANGLE_GAIN_EXPEDITION, ANGLE_GAIN_EXPEDITION_CARS,
  ANGLE_LOW_SPEED_DEFAULT, ANGLE_LOW_SPEED_EXPEDITION,  # what angle mode does below about 45 mph
  BP_ANGLE_LIMITS, LANE_CHANGE_FACTOR_BP, LANE_CHANGE_FACTOR_LOW,  # rate-limit tables, lane-change factor table
)
from .values import MODEL_T_IDXS  # model time axis
from ..params.manifest import default, value  # read a setting (or its default)

# DBC ``LatCtlPath_An_Actl`` (rad) — panda safety uses the same in ``ford.h``; the PSCM enforces it too.
FORD_DBC_PATH_ANGLE_MIN = -0.5  # path angle signal minimum, rad
FORD_DBC_PATH_ANGLE_MAX = 0.5235  # path angle signal maximum, rad
# The largest path_angle, either way, as this file holds it. The car controller sends -path_angle (step_lateral in
# carcontroller_ext.py), so the signal's minimum bounds this value from above. The signal is unsigned on the wire
# (11 bits, offset -0.5): a value 0.0005 below its minimum packs as its maximum, +0.5235, a full-scale command the other
# way. The other side keeps the -0.5 it had, so both directions have the same limit and the wire never carries more
# than +-0.5.
PATH_ANGLE_LIMIT = -FORD_DBC_PATH_ANGLE_MIN  # +/- 0.5 rad either way


# PSCM d_ref (m) vs speed (m/s) — 6 points; above ~55.6 m/s use plateau + optional cap to 5 m.
_PSCM_DREF_SPEEDS_MS = (0.0, 4.17, 27.78, 41.67, 50.0, 55.56)  # speed points, m/s
_PSCM_DREF_M = (0.5, 0.95, 1.4, 2.075, 2.75, 3.875)  # PSCM lookahead distance at each, m (not used today)

# Variable lookup time (VLT): curvature_lookup_time adapts to speed and curvature magnitude.
# t_lookup = t_base + t_extra_max × speed_factor(v) × kappa_factor(|κ|)
# t_base = liveDelay.lateralDelay + DT_MDL — always matches the planner's pre-compensation floor.
# Extra lookahead collapses toward zero at high speed (PSCM responds faster)
# and at large curvature (prevents blend importing a "start unwinding" signal too early).
# model loop period, s
_DT_MDL = 0.05                       # model loop period (matches common/realtime.py)
# up to 0.10 s extra lookahead
_VLT_T_EXTRA_MAX = 0.10              # max extra lookahead above t_base
# 25 mph in m/s
_VLT_V_LOW_MS   = 25.0 * 0.44704    # 25 mph — full extra lookahead at or below this speed
# 55 mph in m/s
_VLT_V_HIGH_MS  = 55.0 * 0.44704    # 55 mph — no extra lookahead at or above this speed
# 1/m (200 m radius)
_VLT_KAPPA_FULL  = 0.005             # 1/m — full extra lookahead below this curvature (200m+ radius)
# 1/m (50 m radius)
_VLT_KAPPA_TAPER = 0.020             # 1/m — no extra lookahead above this curvature (50m radius)

# Rate cap on path_angle magnitude DECREASE during PSCM LimitReached (rad/call = 0.40 rad/s).
# Both model and planner naturally drop path_angle ~0.36 rad/s at a sharp 90° apex, while the PSCM is
# physically pinned and cannot execute the rapidly falling desired angle. The resulting actual-vs-desired
# gap (up to 47° observed) causes a snap correction the moment the PSCM is released. This cap limits
# the desired-angle drop rate to what the PSCM can reasonably track, at the cost of holding the car
# slightly more in the curve during saturation.
# BluePilot: this strategy runs once per STEER_STEP (CarControllerParams.STEER_STEP=5), i.e. once
# every 5th 100Hz control tick = 20Hz, not every tick. The original 0.004 rad/call value (and its
# "50Hz" comment, corrected above) was authored 2026-05-11 on bp-sid-simple, which had already
# switched STEER_STEP 5->1 (true 100Hz) on 2026-04-22 -- so it was tuned at 100Hz real cadence
# even though its own comment mistakenly said 50Hz. Scaled x5 here to restore the same real-world
# 0.40 rad/s (23 deg/s) unwind rate on this branch's actual 20Hz cadence.
# rad per frame: 0.40 rad/s
_PSCM_SAT_UNWIND_RATE = 0.02        # rad/call (0.02 * 20Hz = 0.40 rad/s)

# No "stall blip" (bluepilot-lateral #82). Angle mode used to send a 300 ms inactive pulse (mode 0, all zeros) after a
# driver press of 0.5 s or more, and when the deviation clip held the command near a lagging car, meant to reset the PSCM's
# reduced response after a press. #82 measured on a Mach-E's module that the pulse resets nothing: 90% of the asked torque
# is back 0.9 s after the hand-off without it, 2.7 s with it. On a 2023 Expedition (2026-12-15 to 12-19) it fired 349
# times, 40 of them with more than 0.5 m/s^2 requested.


# where the low speed floor (values.AngleLowSpeed) fades back to the car's own speed, m/s: none of it at 4.5, all of it from 9.
# Below 9 m/s the deviation clip no longer bounds the command, and the module's answer was only measured with small angles.
_FLOOR_FADE_MS = (4.5, 9.0)
# the plan blend's low speed share holds up to 40 mph and becomes the usual one by 55 mph, m/s
_PLAN_BLEND_SPEED_MS = (40.0 * 0.44704, 55.0 * 0.44704)


# the speed that turns curvature into path angle: the car's own, held up to the platform's floor
def path_angle_speed(v_ego_ms: float, floor_ms: float) -> float:
  v = max(float(v_ego_ms), 0.0)  # no negative speeds
  if floor_ms <= v:  # no floor, or already above it...
    return v  # ...the car's own speed
  return v + (floor_ms - v) * float(interp(v, _FLOOR_FADE_MS, (0.0, 1.0)))  # held up to the floor, faded out at a crawl


# PSCM lookahead distance at a speed (not used today; kept from bp-dev)
def pscm_d_ref_m(v_ego_ms: float) -> float:
  v = max(float(v_ego_ms), 0.0)  # no negative speeds
  d = float(np.interp(v, _PSCM_DREF_SPEEDS_MS, _PSCM_DREF_M))  # table lookup
  if v > _PSCM_DREF_SPEEDS_MS[-1]:  # past the last point...
    # The d_ref table ends at 3.875 m; past it the contribution saturates, so cap at 5 m.
    d = min(5.0, d)  # ...cap at 5 m
  return d  # return it


# the angle-mode settings: (name used in this code, setting key)
# the settings angle mode reads (params/manifest.py): (attribute, key)
ANGLE_SETTINGS = (
  ("low_speed_curv_factor", "FordLowSpeedFactor_ang"),  # user gain at low speed
  ("high_speed_curv_factor", "FordHighSpeedFactor_ang"),  # user gain at high speed
  ("user_dampening_factor", "FordHighSpeedDampening_ang"),  # user damping at high speed (gentle curves)
  ("lane_change_factor_high_ang", "lane_change_factor_high_ang"),  # lane change softening at highway speed
  ("enable_lane_positioning_ang", "enable_lane_positioning_ang"),  # the lane centering trim (lane_center_trim.py)
  ("enable_lane_full_mode_ang", "enable_lane_full_mode_ang"),  # off: the trim ignores the lane lines (offset only)
  ("custom_path_offset_ang", "custom_path_offset_ang"),  # user's in-lane offset, m
  ("lane_centering_strength_ang", "lane_centering_strength_ang"),  # how strong the lane-centering trim is
  ("high_speed_plan_blend", "FordPlanBlendHighSpeed_ang"),  # the plan's share of the command from 55 mph
)


# ===== the angle strategy =====
class LateralAngleExt:
  # ANGLE_SETTINGS, set by name from the manifest in __init__ and update_angle_params (types as in params/manifest.py)
  low_speed_curv_factor: float
  high_speed_curv_factor: float
  user_dampening_factor: float
  lane_change_factor_high_ang: float
  enable_lane_positioning_ang: bool
  enable_lane_full_mode_ang: bool
  custom_path_offset_ang: float
  lane_centering_strength_ang: float
  high_speed_plan_blend: float

  def __init__(self, CP, inputs, shared):
    self.CP = CP  # car parameters
    # the user settings (updated from the host's params each frame), at their defaults until then
    for attr, key in ANGLE_SETTINGS:  # each setting...
      setattr(self, attr, default(key))  # ...starts at its default
    # BluePilotLateral's LateralInputs (read) and SharedLateralState (read and written), common to both strategies
    self.inputs = inputs  # shared tracker (model, parameters, measured curvature)
    self.shared = shared  # shared state with curvature mode
    # Predicted-curvature blend for path_angle: pred * b + desired * (1-b); b is the user's high_speed_plan_blend at speed
    # and the platform's own share at low speed (low_speed.plan_blend)
    self.low_speed = ANGLE_LOW_SPEED_DEFAULT  # what this platform does below about 45 mph, set in update_angle_params
    # Max extra VLT above t_base (fixed)
    self.vlt_extra_max = _VLT_T_EXTRA_MAX  # up to 0.10 s extra lookahead
    # Telemetry: final path_angle (rad) after limits (for the BluePilot UI's bp_card_publisher)
    self.bp_path_angle_final = 0.0  # last path angle sent, for the UI
    # High-speed gain factors: set per-platform via carFingerprint in update_angle_params.
    # platform gain: high speed, gentle curves
    self.path_angle_gain_lowC_highV = 1.0   # dampening at high speed, low curvature
    # platform gain: high speed, sharp curves
    self.path_angle_gain_highC_highV = 1.0  # gain at high speed, high curvature
    self.bp_path_angle_gain_lowC_highV = 1.0  # (UI copy)
    self.bp_path_angle_gain_highC_highV = 1.0  # (UI copy)
    # Telemetry copies of the user "feel" multipliers (ANGLE_SETTINGS)
    self.bp_low_speed_curv_factor = 1.0  # (UI copy)
    self.bp_high_speed_curv_factor = 1.0  # (UI copy)
    # BluePilot: angle-mode lane centering trim (advanced lane positioning) -- see
    # lane_center_trim.py and the module docstring above.
    self.lane_center_trim = LaneCenterTrim()  # the lane-centering trim
    # Telemetry: variable curvature lookup time used this frame (s)
    # lookahead used this frame, for the UI
    self.bp_curvature_lookup_time = _VLT_T_EXTRA_MAX + 0.3725  # warm start at ~0.5s
    # BluePilot: error-clipped kappa path_angle was derived from -- carcontroller_ext.py reads this as
    # shadow_curvature for ford.h's angle-mode deviation check. Actively consumed, not telemetry.
    self.bp_kappa_cmd = 0.0  # the target curvature reported to the panda via Lane_Assist_Data1
    # BluePilot: rate-limit diagnostics (the BluePilot UI's controllerStateBP)
    self.bp_angle_rate_limited = False      # path_angle soft-ROC clip actually bit this frame
    self.bp_curvature_rate_limited = False  # equivalent curvature would be rate-limited by curv-mode logic (sim)
    # shadow curvature-mode value for that simulation
    self.sim_curvature_last = 0.0           # shadow curvature-mode last for the curvatureRateLimited sim
    # Exit detection: track previous desired curvature to sense when planner is actively reducing
    self._desired_curvature_last = 0.0  # last frame's desired curvature (to sense a curve exit)
    # Human-turn override: while the driver manually turns, lateral is forced inactive (mode 0,
    # all-zero signals) instead of winding path_angle into a stale command the PSCM can't cleanly
    # reconcile on release (2-3 s re-engage dead time observed on Mach-E). See module docstring.
    # The detector itself is in BluePilotLateral's shared state: one detector serves both modes.
    # driver's-turn latch output
    self.angle_human_turn_active = False  # read by BluePilotLateral.step_lateral to force mode 0

  # pick the platform gain pair and read the user settings (every frame)
  def update_angle_params(self, params):
    """Sets per-platform gain defaults and reads user angle-tuning params."""
    fp = getattr(self.CP, 'carFingerprint', '')  # this car's platform name
    if fp in ANGLE_GAIN_EXPEDITION_CARS:  # Expedition...
      low, high = ANGLE_GAIN_EXPEDITION  # ...its gains
    elif fp in ANGLE_GAIN_CANFD_BOF_CARS:  # CAN FD body-on-frame (F-150, etc.)...
      low, high = ANGLE_GAIN_CANFD_BOF  # ...their gains
    elif fp in ANGLE_GAIN_CANFD_SUV_CARS:  # CAN FD SUVs...
      low, high = ANGLE_GAIN_CANFD_SUV  # ...their gains
    else:  # anything else (older CAN cars)...
      low, high = ANGLE_GAIN_CAN  # ...CAN gains
    self.path_angle_gain_lowC_highV = low  # store high-speed gentle-curve gain
    self.path_angle_gain_highC_highV = high  # store high-speed sharp-curve gain
    self.low_speed = ANGLE_LOW_SPEED_EXPEDITION if fp in ANGLE_GAIN_EXPEDITION_CARS else ANGLE_LOW_SPEED_DEFAULT  # low speed values
    if params is not None:  # settings were published...
      for attr, key in ANGLE_SETTINGS:  # ...each one...
        setattr(self, attr, value(params, key))  # ...copy its current value

  # ===== every steering frame (20 Hz) =====
  def update_angle_strategy(self, CC, CS, actuators):
    """
    Curvature from planner (+ optional predicted blend, + lane centering trim) → path_angle via
    ½·κ·d_ref. c0 (path_offset) is always zero on the wire; the lane centering trim lives entirely
    in the curvature domain (kappa_cmd), not on c0. c2 and c3 are zero.
    Blended κ is not passed through Ford c2 rate / DBC limits (those target the curvature actuator).
    """
    v_ego = float(CS.out.vEgoRaw)  # speed, m/s
    # lookahead distance (unused)
    d_ref = pscm_d_ref_m(v_ego)  # noqa: F841  # BluePilot: unused today; kept verbatim from bp-dev

    curvature_rate = 0.0  # curvature rate: always 0
    path_offset = 0.0  # path offset: always 0
    path_angle = 0.0  # path angle: computed below
    ramp_type = 0  # ramp type
    lateral_uncertainty = 0.0  # torque bar: 0 in angle mode
    precision = 1  # precise mode

    if not CC.latActive:  # ===== openpilot not steering: reset everything and send zeros =====
      self.shared.path_angle_last = 0.0  # path angle memory 0
      self.bp_path_angle_final = 0.0  # UI value 0
      self.bp_angle_rate_limited = False  # UI flag off
      self.bp_curvature_rate_limited = False  # UI flag off
      self.shared.bp_curvature_deviation_limited = False  # UI flag off
      self.sim_curvature_last = 0.0  # simulation memory 0
      # Publish the shadow curvature from the measured curvature while inactive. LKA keeps
      # carrying angle_mode_engaged whenever angle mode is configured (independent of
      # latActive), and ford.h latches the shadow from every LKA frame -- so the latched
      # value must track reality here, not sit at a stale zero. Otherwise the first enabled
      # LMC frame after (re-)engage races LKA's 33Hz latch against LMC's 20Hz enable bit and
      # ford.h's deviation check compares a zero shadow against real measured curvature.
      # (ford.h skips the check while steer_control_enabled is 0, so the value is free to
      # follow the measurement during the inactive period itself.)
      self.bp_kappa_cmd = self.inputs.get_shadow_of_measurement(CS)  # report measured curvature (kept inside the panda's band) while inactive
      self.shared.human_turn_detector.reset()  # reset the driver's-turn latch
      self.angle_human_turn_active = False  # latch off
      self.lane_center_trim.reset()  # reset the lane-centering trim
      self.shared.precision_type = 1  # precise mode
      return LateralResult(  # return all zeros (curvature 0, path angle 0, ramp 0)
        apply_curvature=0.0,
        curvature_rate=0.0,
        path_offset=0.0,
        path_angle=0.0,
        ramp_type=0,
        precision_type=1,
        lateralUncertainty=0.0,
      )

    # Human-turn override: sustained driver press + large wheel angle → force lateral inactive
    # (BluePilotLateral.step_lateral drops mode to 0; all signals are zero on the wire) so path_angle can't wind
    # into a stale command while the driver turns. Always on in angle mode (no param gate) -- the
    # curv-suffixed human-turn toggle belongs to curvature mode's reset strategy, and the Mach-E
    # PSCM re-engage stall this prevents is not something a user should be able to opt out of.
    # On release, no jump seed: path_angle_last is 0, so the normal flow below ramps the command
    # back in through the soft ROC -- generous at human-turn speeds.
    self.angle_human_turn_active = self.shared.human_turn_detector.update(  # driver's-turn latch (always enabled in angle mode)
      True, CS.out.steeringPressed, CS.out.steeringAngleDeg)
    if self.angle_human_turn_active:  # ===== driver's turn: send zeros (the controller sends the inactive frame) =====
      self.shared.path_angle_last = 0.0  # path angle memory 0 (ramp back in from zero afterwards)
      self.bp_path_angle_final = 0.0  # UI 0
      self.bp_angle_rate_limited = False  # UI flag off
      self.bp_curvature_rate_limited = False  # UI flag off
      self.shared.bp_curvature_deviation_limited = False  # UI flag off
      self.sim_curvature_last = 0.0  # simulation memory 0
      # Truthful shadow during the override (mirrors the inactive path -- see the comment
      # there): the driver is steering, so the honest command is the car's actual curvature,
      # and the panda-latched shadow stays current for the re-engage frame.
      self.bp_kappa_cmd = self.inputs.get_shadow_of_measurement(CS)  # report measured curvature to the panda
      # Keep exit detection current so resume doesn't compare against a stale pre-turn value.
      self._desired_curvature_last = float(actuators.curvature)  # keep the exit detector current
      self.lane_center_trim.reset()  # reset the trim
      self.shared.precision_type = 1  # precise mode
      return LateralResult(  # return all zeros
        apply_curvature=0.0,
        curvature_rate=0.0,
        path_offset=0.0,
        path_angle=0.0,
        ramp_type=0,
        precision_type=1,
        lateralUncertainty=0.0,
      )

    self.shared.precision_type = 1  # ===== normal steering =====
    precision = 1  # precise mode
    # vehicle parameters (unused)
    LP = self.inputs.lp  # noqa: F841  # BluePilot: unused today; kept verbatim from bp-dev
    desired_curvature = float(actuators.curvature)  # openpilot's desired curvature (setpoint)

    # Variable lookup time: t_base tracks planner pre-compensation; extra tapers on high speed and large curves.
    # Cap liveDelay at 0.15s for VLT purposes. liveDelay can calibrate up to ~420ms on some runs, which inflates
    # VLT to 0.6s and pushes the model lookahead 5m into the curve. At that depth the model sees full peak
    # curvature, kappa_entering stays True, and the exit-biased blend is permanently disabled — causing the car
    # to command max path_angle through the entire apex. 0.15s gives t_base ≤ 0.20s and VLT ≤ 0.33s, restoring
    # the 2.8m lookahead that kept kappa_entering False at the apex in successful earlier runs.
    _t_base = float(clip(self.inputs.lateral_delay, 0.1, 0.15)) + _DT_MDL  # base lookahead = learned delay (clamped 0.10-0.15 s) + 0.05 s
    _speed_factor = float(interp(v_ego, [_VLT_V_LOW_MS, _VLT_V_HIGH_MS], [1.0, 0.0]))  # extra-lookahead speed factor: 1 at 25 mph, 0 at 55 mph
    # Direction-aware kappa factor: on curve ENTRY (model shows more curvature at t_base than planner now),
    # keep full lookahead so pre-steering begins early. On exit/apex, taper by magnitude to prevent unwind.
    _kappa_at_t_base = 0.0  # model's curvature at the base lookahead (start 0)
    if self.inputs.model is not None and len(self.inputs.model.orientationRate.z) >= 17:  # model available...
      _curvatures_ref = np.array(self.inputs.model.orientationRate.z) / max(0.01, v_ego)  # ...predicted curvature along the path
      _kappa_at_t_base = abs(float(interp(_t_base, MODEL_T_IDXS, _curvatures_ref)))  # ...at the base lookahead (magnitude)
    _kappa_entering = _kappa_at_t_base > abs(desired_curvature)  # curve ahead is tighter than now = entering a curve
    if _kappa_entering:  # entering...
      # ...full extra lookahead
      _kappa_factor = 1.0  # curve deepening ahead: full extra lookahead for gradual entry
    else:  # otherwise...
      # ...taper extra lookahead: full below 0.005 1/m, none above 0.02 1/m
      _kappa_factor = float(interp(abs(desired_curvature), [_VLT_KAPPA_FULL, _VLT_KAPPA_TAPER], [1.0, 0.0]))
    curvature_lookup_time = _t_base + self.vlt_extra_max * _speed_factor * _kappa_factor  # lookahead = base + extra x speed factor x curvature factor
    self.bp_curvature_lookup_time = curvature_lookup_time  # for the UI

    predicted_curvature = 0.0  # predicted curvature (start 0)
    if self.inputs.model is not None and len(self.inputs.model.orientationRate.z) >= 17:  # model available...
      curvatures = np.array(self.inputs.model.orientationRate.z) / max(0.01, v_ego)  # ...predicted curvature along the path
      predicted_curvature = float(  # ...at the chosen lookahead
        interp(curvature_lookup_time, MODEL_T_IDXS, curvatures)
      )

    b = float(interp(v_ego, _PLAN_BLEND_SPEED_MS, [self.low_speed.plan_blend, self.high_speed_plan_blend]))  # blend share
    b = float(clip(b, 0.0, 1.0))  # keep it between 0 and 1

    # Exit-biased blend: near the PSCM authority limit or while the planner is actively
    # reducing curvature (exit detected), drop model prediction weight from 60% → ~15%.
    # This lets the planner's natural unwind dominate instead of being diluted by a model
    # prediction that still sees the curve (→ seg-14 slow unwind) or that snaps when its
    # lookahead window crosses the curve exit (→ seg-17 snap + reverse PSCM hit).
    # Normal gentle curves are unaffected: no PSCM limit, no falling desired → full b=0.60.
    _pscm_lim = getattr(CS, 'lat_ctl_lim_stat', 0)  # the PSCM's limit status, if the car state has one
    # In angle mode, LatCtlLim_D_Stat (→ lat_ctl_lim_stat) does not fire.
    # Previously used angleState.saturated (CtrSat) as a proxy, but CtrSat fires whenever the car
    # lags the commanded path_angle by > 2.5° — which happens during any normal curve entry.
    # That caused a positive-feedback flat-line: under-steer → CtrSat → path_angle frozen → more under-steer.
    # Use DBC-limit proximity instead: only block when path_angle is already near the ±0.5 rad CAN limits,
    # which is the only condition where the anti-snap unwind rate cap makes physical sense.
    # path angle already within 10% of the signal's end of range?
    _dbc_sat = (self.shared.path_angle_last >= FORD_DBC_PATH_ANGLE_MAX * 0.90 or
                self.shared.path_angle_last <= FORD_DBC_PATH_ANGLE_MIN * 0.90)
    _in_hard_sat = _pscm_lim >= 2 or _dbc_sat  # PSCM at its limit, or path angle near the end of range
    # BluePilot: per-call delta threshold. The original 0.002 was authored 2026-05-07 on
    # bp-sid-simple (9c3d000fd), which ran STEER_STEP=1 (true 100Hz, switched 2026-04-22) -- so it
    # was tuned to trigger on planner unwind faster than 0.2 (1/m)/s. Scaled x5 here to restore
    # that same real-world trigger rate on this branch's actual 20Hz cadence; unscaled it fired at
    # 0.04 (1/m)/s, collapsing the model blend on mild straightening instead of genuine exits.
    # Same bug class and fix as _PSCM_SAT_UNWIND_RATE and _soft_roc above.
    # desired curvature dropped by more than 0.010 since last frame (planner unwinding)
    _desired_falling = abs(desired_curvature) < abs(self._desired_curvature_last) - 0.010
    _on_exit_near_limit = not _kappa_entering and (_pscm_lim >= 1 or _in_hard_sat or _desired_falling)  # leaving a curve and near a limit or unwinding
    b_blend = float(clip(b * 0.25, 0.0, 1.0)) if _on_exit_near_limit else b  # then cut the model share to a quarter (planner dominates), else normal share
    requested_curvature = predicted_curvature * b_blend + desired_curvature * (1.0 - b_blend)  # requested = blend of predicted and desired
    self._desired_curvature_last = desired_curvature  # remember desired for next frame

    if self.inputs.model is not None:  # model available...
      self.lane_change = self.inputs.model.meta.laneChangeState in (1, 2, 3)  # ...lane change states 1-3
    else:  # (no model)
      self.lane_change = False  # ...no lane change

    lane_change_factor = interp(  # lane-change factor: 0.95 at low speed, the UI's value at highway speed
      v_ego, LANE_CHANGE_FACTOR_BP, [LANE_CHANGE_FACTOR_LOW, self.lane_change_factor_high_ang]
    )
    if self.lane_change and self.inputs.model is not None:  # lane change in progress:
      if self.inputs.model.meta.laneChangeDirection == 1 and requested_curvature < 0:  # changing left with a left request...
        requested_curvature *= lane_change_factor  # ...soften it
        precision = 0  # ...comfort mode
      elif self.inputs.model.meta.laneChangeDirection == 2 and requested_curvature > 0:  # changing right with a right request...
        requested_curvature *= lane_change_factor  # ...soften it
        precision = 0  # ...comfort mode
    self.shared.precision_type = precision  # store precision mode

    # Use planner / predicted κ directly for the κ → path_angle map; we are not sending κ on CAN.
    kappa_cmd = float(requested_curvature)  # the curvature we aim for

    # BluePilot: lane centering trim (advanced lane positioning) -- nudges kappa_cmd toward true
    # lane-line center + user offset, gated on lane-line confidence and disabled during lane
    # changes (see lane_center_trim.py). Applied here, before the deviation clip below, so the
    # trimmed value inherits every limiter this file already applies to kappa_cmd instead of
    # bypassing them.
    kappa_cmd = self.lane_center_trim.update(  # nudge it toward lane center + user offset (if enabled)
      kappa_cmd, self.inputs.model, v_ego, self.enable_lane_positioning_ang,
      self.custom_path_offset_ang, self.lane_centering_strength_ang,
      CC.latActive, self.lane_change, self.enable_lane_full_mode_ang)

    # BluePilot: clip kappa_cmd to current_curvature (measured, from yaw rate) +- CURVATURE_ERROR,
    # mirroring lateral_curv_ext.py's apply_ford_curvature_limits_ext exactly (same formula, same
    # v_ego > 9 gate, same CarControllerParams.CURVATURE_ERROR tolerance). Without this, kappa_cmd
    # (and therefore path_angle, and the shadow_curvature sent to ford.h) can legitimately lead the
    # measured curvature by more than ford.h's angle-error tolerance during normal curve entry/exit
    # -- the shadow-curvature deviation check (ford_shadow_curvature_error_check) would then block
    # routinely, not just on genuine pothole/override divergence. Curvature mode has always clipped
    # here; this brings angle mode's actual steering intent in line with that proven behavior rather
    # than only clipping the value reported to panda (which would make the check a no-op).
    current_curvature = self.inputs.get_current_curvature(CS)  # measured curvature now
    self.shared.bp_curvature_deviation_limited = False  # start: not clipped
    if v_ego > 9:  # above 9 m/s:
      _kappa_cmd_pre_error_clip = kappa_cmd  # remember value before the clip
      kappa_cmd = float(clip(kappa_cmd, current_curvature - CarControllerParams.CURVATURE_ERROR,  # clamp to within CURVATURE_ERROR of measured
                            current_curvature + CarControllerParams.CURVATURE_ERROR))
      # BluePilot: did this clip actually constrain kappa_cmd this frame (deviation from measured,
      # not rate-of-change)? The BluePilot UI's deviation flag.
      self.shared.bp_curvature_deviation_limited = bool(abs(kappa_cmd - _kappa_cmd_pre_error_clip) > 1e-9)  # did the clamp change it? (UI flag)
      # With the pinion source on the panda checks against its own measurement, not this one. Keep the command in
      # the part of the window above that the panda also accepts (InputTracker.clip_command_to_panda_band); it never
      # leaves that window, and the flag above stays the deviation clip's alone. Untouched with the yaw source.
      kappa_cmd = self.inputs.clip_command_to_panda_band(kappa_cmd, current_curvature - CarControllerParams.CURVATURE_ERROR,
                                                         current_curvature + CarControllerParams.CURVATURE_ERROR, CS)

    # torque bar not used in angle mode
    lateral_uncertainty = 0.0  # no curvature-limit ladder until angle-mode torque display is defined

    # Speed-interpolated gain: at low speed both curves use fixed values; at high speed the params take effect.
    # gentle-curve gain: 1.0 (or the platform's) at 30 mph (13.5 m/s), platform gain x user damping at 60 mph (26.8 m/s).
    # A platform's own value stops at the user's sharp-curve gain, and never goes under every platform's 1.0.
    low_speed_gentle_gain = min(self.low_speed.gentle_gain, max(1.0, 1.30 * self.low_speed_curv_factor))
    self.low_gain_calc = interp(
      v_ego, [13.5, 26.82], [low_speed_gentle_gain, (self.path_angle_gain_lowC_highV * self.user_dampening_factor)]
    )
    # sharp-curve gain: 1.30 x user low-speed factor at 30 mph, platform gain x user high-speed factor at 60 mph
    self.high_gain_calc = interp(v_ego, [13.5, 26.82], [(1.30 * self.low_speed_curv_factor), (self.path_angle_gain_highC_highV * self.high_speed_curv_factor)])

    # As the curve gets bigger, we will need a little boost to the signal to to not understeer
    # pick the gain by curvature: gentle below 0.0007 1/m, sharp above 0.001 1/m, blended between
    self.curvature_factor = interp(abs(kappa_cmd), [0.0007, 0.001], [self.low_gain_calc, self.high_gain_calc])

    # path angle = curvature x speed x gain; the speed is held up to the platform's low speed floor, if it has one
    path_angle_calc = kappa_cmd * path_angle_speed(v_ego, self.low_speed.floor) * self.curvature_factor
    path_angle = path_angle_calc  # the path angle to send (before limits)

    # PSCM authority limit clamp.
    # On CANFD Fords in angle mode, LatCtlLim_D_Stat does not fire, so _pscm_lim stays 0.
    # _in_hard_sat (computed above) combines _pscm_lim >= 2 with _dbc_sat (path_angle near ±0.5 rad limit).
    # LimitClose (_pscm_lim >= 1 only): block magnitude increases — exit-biased blend provides unwind.
    # Hard saturation (_in_hard_sat): block increases AND rate-limit decreases to _PSCM_SAT_UNWIND_RATE.
    #   Without the decrease cap, model+planner drop path_angle at ~0.36 rad/s at a sharp apex,
    #   driving desired steering 30°+ ahead of actual while the PSCM is pinned, causing a snap when released.
    if _in_hard_sat:  # PSCM at its hard limit (or path angle near end of range):
      _last = self.shared.path_angle_last  # last path angle
      _last_mag = abs(_last)  # its size
      _curr_mag = abs(path_angle)  # new size
      # growing: hold the last value
      if _curr_mag > _last_mag:  # magnitude growing — block
        path_angle = _last  # (hold)
      # shrinking faster than 0.02 rad per frame: limit the shrink
      elif _last_mag - _curr_mag > _PSCM_SAT_UNWIND_RATE:  # decreasing too fast — rate-limit
        _limited_mag = _last_mag - _PSCM_SAT_UNWIND_RATE  # new size = last size - 0.02
        path_angle = float(_limited_mag if _last >= 0 else -_limited_mag)  # keep the sign
    # PSCM close to its limit: don't let path angle grow
    elif _pscm_lim >= 1:  # LimitClose (F150/non-angle-mode only): block increases only
      path_angle = float(clip(path_angle, -abs(self.shared.path_angle_last), abs(self.shared.path_angle_last)))  # clamp to last size

    path_angle = min(PATH_ANGLE_LIMIT, max(-PATH_ANGLE_LIMIT, path_angle))  # clamp to +/- 0.5 rad

    # Soft ROC limit — unconditional, slightly tighter than ford.h, applied before the
    # hardware bypass in ford.h is re-enabled.  Lets us observe whether the limit would
    # suppress control and tune it, while the PSCM still receives the clipped value.
    # BluePilot: this strategy runs once per STEER_STEP (CarControllerParams.STEER_STEP=5), i.e.
    # once every 5th 100Hz control tick = 20Hz, not every tick -- ported "verbatim from bp-sid-simple"
    # (2026-06-13), which runs STEER_STEP=1 (true 100Hz, switched 2026-04-22). The y-values below are
    # scaled x5 from the original [0.011, 0.011, 0.0085, 0.0018] to restore the same real-world rate
    # (63/63/49/10 deg/s at v=9-10/15/25) on this branch's actual 20Hz cadence. See ford.h's
    # FORD_PATH_ANGLE_LIMITS, which must mirror this scaling (x1.02 looser) to stay a true backstop.
    # soft rate limit by speed (rad per frame): 0.055 at 9-10 m/s, 0.0425 at 15, 0.009 at 25
    _soft_roc = float(interp(v_ego, [9., 10., 15., 25.], [0.055, 0.055, 0.0425, 0.009]))
    _path_angle_pre_roc = path_angle  # remember value before the rate limit
    path_angle = float(clip(path_angle,  # clamp around last frame's path angle
                            self.shared.path_angle_last - _soft_roc,
                            self.shared.path_angle_last + _soft_roc))
    # BluePilot: did the soft ROC clip actually limit the path_angle we wanted to send this frame?
    self.bp_angle_rate_limited = bool(abs(path_angle - _path_angle_pre_roc) > 1e-9)  # did the rate limit change it? (UI flag)

    # c0 always zero -- no centering trim in angle mode.
    path_offset = 0.0  # path offset 0

    # Telemetry / state
    self.bp_path_angle_gain_lowC_highV = self.path_angle_gain_lowC_highV  # (UI copy)
    self.bp_path_angle_gain_highC_highV = self.path_angle_gain_highC_highV  # (UI copy)
    self.bp_low_speed_curv_factor = self.low_speed_curv_factor  # (UI copy)
    self.bp_high_speed_curv_factor = self.high_speed_curv_factor  # (UI copy)
    self.shared.path_angle_last = path_angle  # remember path angle for next frame
    self.bp_path_angle_final = path_angle  # (UI copy)
    # BluePilot: the error-clipped kappa path_angle was derived from -- carcontroller_ext.py reads this
    # as shadow_curvature for ford.h's angle-mode deviation check (see fordcan_ext.create_lka_msg).
    # Not just telemetry: an actively-consumed value, unlike the removed *_kappa_cmd_raw stubs.
    # While the driver is pressing (before the human-turn override latches), the clipped planner
    # kappa can't follow the wheel: the driver moves the measured curvature faster than the
    # deviation clip tracks it, so the shadow can exit ford.h's error band mid-curve -- the one
    # in-drive lateral safety block observed across ~3h of replayed road-test routes was exactly
    # this (driver fighting a sustained curve with the mode still enabled). The honest command
    # during a press is the driver's actual curvature.
    # target curvature reported to the panda: measured while the driver presses, else our command
    self.bp_kappa_cmd = self.inputs.get_shadow_of_measurement(CS) if CS.out.steeringPressed else kappa_cmd

    # BluePilot: would the equivalent curvature (kappa_cmd) have been rate-limited by curvature-mode's
    # ROC (apply_std_steer_angle_limits)? kappa_cmd is already error-clipped above (same clip
    # curvature mode applies), so only the rate-of-change portion remains to simulate here.
    # simulate curvature mode's rate limiter on this command (for a UI flag only)
    _equiv_curv_rl = apply_std_steer_angle_limits(kappa_cmd, self.sim_curvature_last, v_ego,
                                                  CS.out.steeringAngleDeg, CC.latActive, BP_ANGLE_LIMITS)
    self.bp_curvature_rate_limited = bool(abs(_equiv_curv_rl - kappa_cmd) > 1e-9)  # would it have been rate-limited? (UI flag)
    self.sim_curvature_last = float(_equiv_curv_rl)  # remember the simulated value

    ramp_type = 2  # ramp type 2 (fast)

    return LateralResult(  # return: curvature 0, path angle carries the command
      apply_curvature=0.0,
      curvature_rate=curvature_rate,
      path_offset=path_offset,
      path_angle=path_angle,
      ramp_type=ramp_type,
      precision_type=self.shared.precision_type,
      lateralUncertainty=lateral_uncertainty,
    )
