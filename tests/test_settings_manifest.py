import re
import unittest

from ..params import manifest
from ..params.manifest import SETTINGS, startup_value
from ..classic.values import FORD_PINION_FITTED_GEOMETRY

PARAMS_KEYS_H = [
  '{"disable_BP_lat_UI", {PERSISTENT | BACKUP, BOOL, "0"}},',
  '{"FordPrefFirmwareLateral", {PERSISTENT | BACKUP, BOOL, "1"}},',
  '{"enable_human_turn_detection_curv", {PERSISTENT | BACKUP, BOOL, "1"}},',
  '{"enable_lane_positioning_curv", {PERSISTENT | BACKUP, BOOL, "0"}},',
  '{"enable_lane_full_mode_curv", {PERSISTENT | BACKUP, BOOL, "0"}},',
  '{"enable_lane_positioning_ang", {PERSISTENT | BACKUP, BOOL, "0"}},',
  '{"enable_lane_full_mode_ang", {PERSISTENT | BACKUP, BOOL, "1"}},',
  '{"FordPrefLateralControl", {PERSISTENT | BACKUP, INT, "0"}},',
  '{"custom_profile_curv", {PERSISTENT | BACKUP, INT, "0"}},',
  '{"lane_change_factor_high_curv", {PERSISTENT | BACKUP, FLOAT, "0.85"}},',
  '{"pc_blend_ratio_high_C_UI_curv", {PERSISTENT | BACKUP, FLOAT, "0.4"}},',
  '{"pc_blend_ratio_low_C_UI_curv", {PERSISTENT | BACKUP, FLOAT, "0.4"}},',
  '{"custom_path_offset_curv", {PERSISTENT | BACKUP, FLOAT, "0.0"}},',
  '{"LC_PID_gain_UI_curv", {PERSISTENT | BACKUP, FLOAT, "1.0"}},',
  '{"FordLowSpeedFactor_ang", {PERSISTENT | BACKUP, FLOAT, "1.0"}},',
  '{"FordHighSpeedFactor_ang", {PERSISTENT | BACKUP, FLOAT, "1.0"}},',
  '{"FordHighSpeedDampening_ang", {PERSISTENT | BACKUP, FLOAT, "1.0"}},',
  '{"lane_change_factor_high_ang", {PERSISTENT | BACKUP, FLOAT, "1.0"}},',
  '{"custom_path_offset_ang", {PERSISTENT | BACKUP, FLOAT, "0.0"}},',
  '{"lane_centering_strength_ang", {PERSISTENT | BACKUP, FLOAT, "0.25"}},',
  '{"FordPlanBlendHighSpeed_ang", {PERSISTENT | BACKUP, FLOAT, "0.5"}},',
  '{"FordPrefSteerAngleCurvature", {PERSISTENT | BACKUP, BOOL, "0"}},',
]


class TestSettingsManifest(unittest.TestCase):
  def test_entries_are_consistent(self):
    keys = [s.key for s in SETTINGS]
    self.assertEqual(len(keys), len(set(keys)))
    for s in SETTINGS:
      with self.subTest(key=s.key):
        self.assertIs(type(s.default), s.type)
        self.assertTrue(s.label and s.description)
        if s.range is not None:
          self.assertLessEqual(s.range[0], s.default)
          self.assertLessEqual(s.default, s.range[1])

  def test_one_read_rule(self):
    """A published, parseable value is used; missing, empty or unparsable gives the default."""
    for raw, expected in ((True, True), (1, True), ("1", True), (b"1", True), (" True ", True),
                          (False, False), (0, False), ("0", False), ("false", False),
                          (None, False), ("", False), ("maybe", False)):
      self.assertIs(startup_value({"disable_BP_lat_UI": raw}, "disable_BP_lat_UI"), expected, repr(raw))
    self.assertIs(startup_value({}, "disable_BP_lat_UI"), False)

  def test_angle_lanefull_defaults_on(self):
    """Angle mode's Lanefull (#58) defaults on: missing, empty or unparsable keeps it on; "0" turns it off."""
    from ..params.manifest import value
    from ..params.param_store import ParamStore
    for raw in (None, b"", b"x"):
      store = ParamStore(() if raw is None else (("enable_lane_full_mode_ang", raw),))
      self.assertIs(value(store, "enable_lane_full_mode_ang"), True, raw)
    self.assertIs(value(ParamStore((("enable_lane_full_mode_ang", b"0"),)), "enable_lane_full_mode_ang"), False)

  def test_who_steers_is_read_at_car_init_and_never_tuning(self):
    """The two settings that choose who steers are read once, at car init (the panda is told then), and a host never
    grays them out; every other setting is BluePilot's own lateral's tuning."""
    from ..params.manifest import PER_FRAME_KEYS, STARTUP, TUNING_KEYS
    chooser = ("disable_BP_lat_UI", "FordPrefFirmwareLateral")
    for key in chooser:
      setting = next(s for s in SETTINGS if s.key == key)
      self.assertEqual(setting.read, STARTUP)
      self.assertNotIn(key, TUNING_KEYS)
      self.assertNotIn(key, PER_FRAME_KEYS)
    self.assertEqual(set(TUNING_KEYS), {s.key for s in SETTINGS} - set(chooser))
    self.assertIs(startup_value({}, "FordPrefFirmwareLateral"), True)  # on by default
    self.assertIs(startup_value({"FordPrefFirmwareLateral": "0"}, "FordPrefFirmwareLateral"), False)  # a stored off wins
    firmware = next(s for s in SETTINGS if s.key == "FordPrefFirmwareLateral")
    self.assertTrue("on by default" in firmware.description.lower())

  def test_startup_keys_are_the_settings_read_at_car_init(self):
    """Car init reads these once (the panda is told then), so a host lets one be changed only while the car is off and
    the change applies at the next start; each one's description says so, and none promises a restart."""
    from ..params.manifest import CHANGE_APPLIES, PER_FRAME_KEYS, STARTUP_KEYS
    self.assertEqual(set(STARTUP_KEYS), {"disable_BP_lat_UI", "FordPrefFirmwareLateral", "FordPrefSteerAngleCurvature"})
    self.assertEqual(set(STARTUP_KEYS) | set(PER_FRAME_KEYS), {s.key for s in SETTINGS})
    self.assertFalse(set(STARTUP_KEYS) & set(PER_FRAME_KEYS))
    for s in SETTINGS:
      with self.subTest(key=s.key):
        self.assertEqual(CHANGE_APPLIES in s.description, s.key in STARTUP_KEYS)
        self.assertNotIn("restarts", s.description)

  def test_firmware_control_is_called_database_tuning(self):
    """Users see FordPrefFirmwareLateral as "Database Tuning", with no Alpha label now that it is on by default;
    the key keeps its name, so a saved setting still applies."""
    setting = next(s for s in SETTINGS if s.key == "FordPrefFirmwareLateral")
    self.assertEqual(setting.label, "Database Tuning")
    self.assertTrue(setting.description.startswith("On by default. "))
    self.assertFalse("alpha" in (setting.label + setting.description).lower())
    self.assertTrue("database" in setting.description)
    self.assertNotIn("table", setting.description)

  def test_params_keys_lines(self):
    self.assertEqual(manifest.params_keys_lines(), PARAMS_KEYS_H)

  def test_pinion_angle_mode_advice_names_the_fitted_platforms(self):
    """Angle mode keeps its command inside the panda's pinion band only on a platform with a fitted row
    (classic/controller.py InputTracker.panda_geometry is None on every other), so the pinion setting gives that advice
    for those platforms alone. A new fitted row fails this until its platform is named here and in the text."""
    names = {"FORD_EXPEDITION_MK4": "Expedition"}
    self.assertEqual(set(FORD_PINION_FITTED_GEOMETRY), set(names))
    description = next(s.description for s in SETTINGS if s.key == "FordPrefSteerAngleCurvature")
    advice = [sentence for sentence in re.split(r"(?<=\.) ", description) if "angle mode" in sentence]
    self.assertTrue(advice)
    for sentence in advice:
      with self.subTest(sentence=sentence):
        self.assertTrue(any(sentence.startswith(f"On the {name},") for name in names.values()))


if __name__ == "__main__":
  unittest.main()
