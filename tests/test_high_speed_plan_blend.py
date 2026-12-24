"""FordPlanBlendHighSpeed_ang: the share of the model's predicted path in angle mode's command from 55 mph."""
import unittest

from ...car.ford.values import CAR
from ..params import manifest
from ..params.manifest import value
from ..params.param_store import ParamStore
from .test_classic_angle_low_speed import _settled

KEY = "FordPlanBlendHighSpeed_ang"
REQUEST = 0.0004


def _share(platform, mph, **params):
  """the predicted path's share of the settled command, from a path that asks for nothing"""
  store = ParamStore(params.items())
  return 1.0 - _settled(platform, mph, REQUEST, predicted=0.0, params=store) / _settled(platform, mph, REQUEST, params=store)


class TestHighSpeedPlanBlend(unittest.TestCase):
  def test_setting_default_and_clamp(self):
    for raw, expected in ((None, 0.5), (b"0.25", 0.25), (b"9", 0.5), (b"-1", 0.0), (b"junk", 0.5)):
      with self.subTest(raw=raw):
        self.assertEqual(value(ParamStore(() if raw is None else ((KEY, raw),)), KEY), expected)
    self.assertIn(KEY, manifest.PER_FRAME_KEYS)

  def test_the_setting_is_the_share_from_55_mph(self):
    for platform in (CAR.FORD_EXPEDITION_MK4, CAR.FORD_F_150_MK14):
      for mph in (55, 70):
        for blend in (0.0, 0.25, 0.5):
          with self.subTest(platform=str(platform), mph=mph, blend=blend):
            self.assertAlmostEqual(_share(platform, mph, **{KEY: str(blend).encode()}), blend, places=6)

  def test_it_changes_nothing_up_to_40_mph(self):
    for platform, low in ((CAR.FORD_EXPEDITION_MK4, 0.0), (CAR.FORD_F_150_MK14, 0.5)):
      for blend in (b"0.0", b"0.25"):
        with self.subTest(platform=str(platform), blend=blend):
          self.assertAlmostEqual(_share(platform, 38, **{KEY: blend}), low, places=6)


if __name__ == "__main__":
  unittest.main()
