"""
BluePilot: every setting the lateral library reads, in one place.

Two of them choose who steers, read once at car init because the panda is told then which check to run:
disable_BP_lat_UI (comma's stock controller) and FordPrefFirmwareLateral (the firmware table's rows, where the
steering module's software has one). The rest tune BluePilot's own lateral (classic/), which steers every car the
firmware rows don't: with FordPrefFirmwareLateral off, or with it on and no row for the module. Those are `tuning`
settings, which a host grays out while firmware control steers the car (classic/ reads none of them then).

Each Setting says what the host stores (key, type, default: its params_keys.h line), what the user
sees (label, description, range: the BluePilot UI's text and limits), and how the library reads it
(at startup, every frame or both; clamped to its range or not). The library reads every setting
through `value` (per frame, from the CarControlSP.params ParamStore) or `startup_value` (get_car's
params dict), with one rule: a published, parseable value is used; missing, empty or unparsable
gives the default.

`python -m <pkg>.bluepilot_lateral.params.manifest` prints the lines for a host's params_keys.h (<pkg>: the host's opendbc package).
"""
from dataclasses import dataclass  # fixed record types
from typing import Literal  # "one of these words" type hint

STARTUP, PER_FRAME, BOTH = "startup", "per-frame", "both"  # when a setting is read: at car start, every frame, or both
# what a startup setting's description says: car init reads it once, and the panda is told then, so a host lets it be
# changed only while the car is off (offroad), on its own settings page and from sunnylink, and the change applies at
# the next start
CHANGE_APPLIES = "Offroad only: change it before the car is started. It applies at the next start."


# one setting: its key, type, default, when it's read, and what the UI shows
@dataclass(frozen=True)
class Setting:
  key: str  # the param name stored on the device
  type: type  # bool, int or float
  default: bool | int | float  # value when unset or unreadable
  read: Literal["startup", "per-frame", "both"]  # startup / per-frame / both
  label: str  # name shown in the UI
  description: str  # help text shown in the UI
  range: tuple[float, float] | None = None  # the UI's limits
  clamp: bool = False  # the library clamps to range (the angle-mode factors only, as BluePilot does)
  # BluePilot's own lateral tuning (classic/): unused, and grayed out by a host, while firmware control steers
  tuning: bool = True


# every lateral setting (the order the UI lists them)
SETTINGS: tuple[Setting, ...] = (
  Setting("disable_BP_lat_UI", bool, False, STARTUP, "Disable BP Lateral Control",
          "Steer with openpilot's stock Ford command instead of BluePilot's. " + CHANGE_APPLIES,
          tuning=False),
  # shown to users as "Database Tuning": the key keeps its first name, so a setting already saved still applies.
  # On by default: a car whose module has a row steers by that row from its next start, and a car without one keeps
  # BluePilot's own lateral. A stored "0" still wins over this default
  Setting("FordPrefFirmwareLateral", bool, True, STARTUP, "Database Tuning",
          "On by default. At each start, read the steering module's software and, when it is in BluePilot's database, " +
          "steer with the tuning the database holds for that module. The BluePilot lateral tuning below is then not used. " +
          "Off, or when the module doesn't answer or isn't in the database: BluePilot's lateral with its tuning. " +
          CHANGE_APPLIES, tuning=False),
  Setting("enable_human_turn_detection_curv", bool, True, PER_FRAME, "Enable Human Turn Detection",
          "Enable detection of human-initiated turns."),
  Setting("enable_lane_positioning_curv", bool, False, PER_FRAME, "Enable Lane Positioning",
          "Enable custom lane positioning controls."),
  Setting("enable_lane_full_mode_curv", bool, False, PER_FRAME, "Enable Lanefull Mode",
          "Enable lanefull mode for lane positioning."),
  Setting("enable_lane_positioning_ang", bool, False, PER_FRAME, "Enable Lane Positioning",
          "Nudge the vehicle toward true lane-line center (plus optional bias) while in angle-primary control."),
  Setting("enable_lane_full_mode_ang", bool, True, PER_FRAME, "Enable Lanefull Mode",
          "Center on the lane lines when they can be trusted. Off: lane positioning applies only the In-Lane Offset to the model's path."),
  Setting("FordPrefLateralControl", int, 0, PER_FRAME, "Primary Control Variable",
          "Curvature matches the existing strategy. Angle uses path_angle as the main actuator (in development).",
          range=(0, 1)),
  # an on/off toggle in the UI, stored as INT
  Setting("custom_profile_curv", int, 0, PER_FRAME, "Use Custom Tuning Profile",
          "Enable custom tuning profile settings.", range=(0, 1)),
  Setting("lane_change_factor_high_curv", float, 0.85, PER_FRAME, "Lane Change Factor High",
          "Scales steering during a lane change (curvature control). Values <1.0 reduce it.", range=(0.5, 1.0)),
  Setting("pc_blend_ratio_high_C_UI_curv", float, 0.4, PER_FRAME, "Predicted Curvature Blend Ratio High",
          "Adjust the high curvature blend ratio (0.0-1.0).", range=(0.0, 1.0)),
  Setting("pc_blend_ratio_low_C_UI_curv", float, 0.4, PER_FRAME, "Predicted Curvature Blend Ratio Low",
          "Adjust the low curvature blend ratio (0.0-1.0).", range=(0.0, 1.0)),
  Setting("custom_path_offset_curv", float, 0.0, PER_FRAME, "In-Lane Offset",
          "Adjust the in-lane offset (-0.5 to 0.5).", range=(-0.5, 0.5)),
  Setting("LC_PID_gain_UI_curv", float, 1.0, PER_FRAME, "Centering PID gain",
          "PID gain for the curvature-mode centering controller. Applies whenever lane positioning is on.",
          range=(0.0, 50.0)),
  Setting("FordLowSpeedFactor_ang", float, 1.0, PER_FRAME, "Low Speed Adjustment Factor",
          "Scales the low-speed steering response in angle mode. Adjust for personal feel. Default 1.0.",
          range=(0.5, 1.5), clamp=True),
  Setting("FordHighSpeedFactor_ang", float, 1.0, PER_FRAME, "High Speed Adjustment Factor",
          "Scales the high-speed steering response in angle mode. Adjust for personal feel. Default 1.0.",
          range=(0.5, 1.5), clamp=True),
  Setting("FordHighSpeedDampening_ang", float, 1.0, PER_FRAME, "High Speed Low Curve Adjustment Factor",
          "Tune adjustment factor for low curve straightaways (highways) at high speeds. If oversteering, reduce. " +
          "If understeering, increase", range=(0.25, 1.25), clamp=True),
  Setting("lane_change_factor_high_ang", float, 1.0, PER_FRAME, "Lane Change Factor High",
          "Scales steering during a lane change (angle control). Values >1.0 boost it.", range=(0.85, 1.5), clamp=True),
  Setting("custom_path_offset_ang", float, 0.0, PER_FRAME, "In-Lane Offset",
          "Adjust the in-lane offset (-0.5 to 0.5).", range=(-0.5, 0.5), clamp=True),
  Setting("lane_centering_strength_ang", float, 0.25, PER_FRAME, "Lane Centering Strength",
          "How much authority the lane centering trim has vs. the model's own path (0.0-1.0).",
          range=(0.0, 1.0), clamp=True),
  Setting("FordPlanBlendHighSpeed_ang", float, 0.5, PER_FRAME, "High Speed Plan Blend",
          "Angle mode steers on a mix of the driving model's steering request and its predicted path; this is the " +
          "predicted path's share from 55 mph. Lower follows the model's request more closely and sooner. If the car " +
          "weaves slowly side to side on the highway, reduce. If the wheel gets busy, raise. Default 0.5 (unchanged).",
          range=(0.0, 0.5), clamp=True),
  Setting("FordPrefSteerAngleCurvature", bool, False, STARTUP, "Use Pinion Yaw Sensor",
          "Measures how the car is turning from the steering pinion angle sensor instead of a faulty RCM yaw sensor " +
          '(symptoms: "Turn Exceeds Steering Limit" warnings, weak curve tracking, "Service AdvanceTrac"). Check with ' +
          "tools/ford_yaw_health_check.py. " + CHANGE_APPLIES + " Not available on the Edge. On the " +
          "Expedition, use it with angle mode; it uses a steering geometry fitted on one standard-wheelbase truck: " +
          "provisional, and not checked on the Expedition MAX."),
)

_BY_KEY = {s.key: s for s in SETTINGS}  # key -> setting, for quick lookup

# what a host publishes in CarControlSP.params every frame (BP_LATERAL_PARAMS in classic/values.py)
PER_FRAME_KEYS = tuple(s.key for s in SETTINGS if s.read != STARTUP)
# read once, at car start (the panda is told then): a host lets one be changed only while the car is off, and the change
# applies at the next start
STARTUP_KEYS = tuple(s.key for s in SETTINGS if s.read == STARTUP)
# what a host grays out while firmware control steers the car
TUNING_KEYS = tuple(s.key for s in SETTINGS if s.tuning)


# turn the stored text into a value of the right type (None if unusable)
def _parse(setting: Setting, raw):
  """The setting's value from what the host gave, or None if there is nothing usable."""
  if isinstance(raw, (bytes, bytearray)):  # raw bytes...
    raw = raw.decode("utf-8", errors="replace")  # ...become text
  if raw is None or raw == "":  # nothing stored...
    return None  # ...unusable
  if setting.type is bool:  # on/off setting:
    if isinstance(raw, (bool, int)):  # already a bool or a number...
      return bool(raw)  # ...use it
    text = str(raw).strip().lower()  # otherwise read the text
    return True if text in ("1", "true") else False if text in ("0", "false") else None  # "1"/"true" = on, "0"/"false" = off, anything else unusable
  try:  # number setting:
    v = setting.type(raw)  # convert it
  except (TypeError, ValueError):  # not a number...
    return None  # ...unusable
  if setting.clamp and setting.range is not None:  # this setting is clamped...
    v = setting.type(min(max(v, setting.range[0]), setting.range[1]))  # ...keep it within its range
  return v  # the value


# a setting's default
def default(key: str):
  return _BY_KEY[key].default


# read a per-frame setting (default if missing or unusable)
def value(params, key: str):
  """A per-frame setting from the host's ParamStore (built from this frame's (key, value) pairs)."""
  setting = _BY_KEY[key]  # look up the setting
  assert setting.read != STARTUP, f"{key} is read at startup only: hosts don't publish it per frame"  # guard: startup-only settings aren't published per frame
  v = _parse(setting, params.get(key))  # parse what the host published
  return setting.default if v is None else v  # default if unusable


# read a startup setting (default if missing or unusable)
def startup_value(params_dict: dict, key: str):
  """A startup setting from get_car's params dict (values as Params returned them)."""
  setting = _BY_KEY[key]  # look up the setting
  assert setting.read != PER_FRAME, f"{key} is read per frame only: hosts don't pass it at startup"  # guard: per-frame-only settings aren't passed at startup
  v = _parse(setting, params_dict.get(key))  # parse what the host stored
  return setting.default if v is None else v  # default if unusable


# (developer tool) print the lines a host needs in its params_keys.h
def params_keys_lines() -> list[str]:
  """A host's params_keys.h entries for every setting."""
  types: dict[type, str] = {bool: "BOOL", int: "INT", float: "FLOAT"}

  def text(s):
    return ("1" if s.default else "0") if s.type is bool else str(s.default)
  return [f'{{"{s.key}", {{PERSISTENT | BACKUP, {types[s.type]}, "{text(s)}"}}}},' for s in SETTINGS]


if __name__ == "__main__":
  print("\n".join(params_keys_lines()))
