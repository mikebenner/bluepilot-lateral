import unittest
from types import SimpleNamespace
from unittest import mock

from ...can import CANPacker
from ...car.ford import fordcan
from ...car.ford.interface import CarInterface
from ...car.ford.values import CAR
from ..classic import controller
from ..classic.controller import ClassicLateral as BluePilotLateral
from ..classic.lateral_curv_ext import PrimaryLateralControl
from ..core.values_ext import FordSafetyFlagsSP


class TestNoStallBlip(unittest.TestCase):
  """Angle mode keeps steering through a hand-off and in a curve it lags: no 300 ms inactive pulse."""

  def setUp(self):
    CP = CarInterface.get_non_essential_params(CAR.FORD_EXPEDITION_MK4)
    self.bp = BluePilotLateral(CP, FordSafetyFlagsSP.BP_LATERAL, CANPacker("ford_lincoln_base_pt"), fordcan.CanBus(CP))
    self.bp.angle.update_angle_params(None)
    self.bp.curv.primary_lateral_control = PrimaryLateralControl.angle

  def frame(self, kappa, v=15., pressed=False, angle=0., measured=None):
    """One steering frame: the mode and the path angle that go on the wire."""
    measured = kappa if measured is None else measured
    CS = SimpleNamespace(out=SimpleNamespace(vEgoRaw=v, steeringPressed=pressed, steeringAngleDeg=angle, yawRate=-measured * v))
    with mock.patch.object(controller.fordcan_ext, "create_lat_ctl2_msg") as msg:
      self.bp.step_lateral(SimpleNamespace(latActive=True), CS, SimpleNamespace(curvature=kappa), 0.)
    a = msg.call_args.args
    return a[2], -a[6]

  def test_steering_continues_after_a_press_is_released(self):
    # both directions, on a straight and in a gentle curve (under the 0.10 rad the pulse used to ask for)
    for kappa in (0., 0.002, -0.002):
      for seconds in (0.5, 1., 3.):
        with self.subTest(kappa=kappa, seconds=seconds):
          self.setUp()
          for _ in range(60):
            before = self.frame(kappa)
          for _ in range(int(seconds * 20)):
            self.assertEqual(self.frame(kappa, pressed=True, angle=10.)[0], 1)
          after = [self.frame(kappa) for _ in range(40)]
          self.assertEqual([m for m, _ in after], [1] * 40)
          self.assertFalse(self.bp.status().stallBlipActive)
          for _, path_angle in after:  # the car was held on the request, so the command stays where it was
            self.assertAlmostEqual(path_angle, before[1], places=6)

  def test_steering_continues_while_the_car_lags_the_plan(self):
    # the plan asks for a 100 m radius at 34 mph and the car stays straight for 4 s: the deviation clip binds throughout
    frames = [self.frame(0.01, measured=0.) for _ in range(80)]
    self.assertTrue(self.bp.shared.bp_curvature_deviation_limited)
    self.assertEqual([m for m, _ in frames], [1] * 80)
    self.assertGreater(abs(frames[-1][1]), 0.)

  def test_a_drivers_turn_still_pauses_steering(self):
    # the press starts near straight and winds the wheel past 45 degrees (human_turn.py)
    modes = [self.frame(0.002, pressed=True, angle=min(10. * i, 90.))[0] for i in range(40)]
    self.assertEqual(modes[-1], 0)
    self.assertTrue(self.bp.status().humanTurnLateralPaused)


if __name__ == "__main__":
  unittest.main()
