#!/usr/bin/env python3
"""
BluePilot Ford lateral, pinion source: the Python side keeps what it sends inside the panda's own band.

With STEER_ANGLE_CURVATURE the panda measures curvature from the raw pinion angle through its fixed geometry row. The
Python side adds the learned angle offset and roll, and on a platform without a fitted row it also uses the learned
steer ratio and stiffness. A command at the edge of the Python deviation clip (+-0.002 of the Python measurement) can
then sit outside the panda's band (+-0.003 of the panda's), and the panda drops the frame. InputTracker computes the
panda's measurement by the panda's own arithmetic and keeps the command in the part of the deviation window that is
also inside the panda's band, less a margin.

These tests pin the band's row to the C table for every fitted platform, check the fitted platform's own measurement, run
the angle strategy tick after tick with the two measurements apart, and put a command past the band through the
compiled firmware with and without the clip. The Expedition measures with its fitted row, so with no offset or roll
its two measurements are the same; the tests set the distance between them directly (measure_at).
"""
import math
import unittest
from types import SimpleNamespace

from ....can import CANPacker
from ....car.ford import fordcan
from ....car.ford.interface import CarInterface
from ....car.ford.values import CAR, CarControllerParams
from ....car.vehicle_model import VehicleModel, calc_slip_factor
from ...classic.controller import ClassicLateral, InputTracker, fitted_pinion_curvature
from ...classic.lateral_inputs import VehicleParamsView
from ...core.values_ext import FordSafetyFlagsSP
from ...classic.values import (
  FORD_PINION_FITTED_GEOMETRY, FORD_PINION_GEOMETRY_INDEX, PANDA_BAND_MIN_SPEED, PINION_SHADOW_BAND,
  PINION_SHADOW_BAND_MARGIN,
)
from .classic_common import (
  BPFordTestCase, CURVATURE_TO_CAN, CURVATURE_ERROR_MIN_SPEED, MAX_CURVATURE_ERROR_CAN_PINION, SMALL_ANGLE, pinion_geometry_table,
)
from .test_ford_classic_pinion import pinion_param_sp

EXPEDITION = "FORD_EXPEDITION_MK4"
GEOMETRY = pinion_geometry_table()


def safety_param(platform: str, pinion: bool = True) -> int:
  return pinion_param_sp(FORD_PINION_GEOMETRY_INDEX[platform]) if pinion else int(FordSafetyFlagsSP.BP_LATERAL)


def car_state(speed: float, angle_deg: float, pressed: bool = False):
  return SimpleNamespace(out=SimpleNamespace(vEgoRaw=speed, steeringAngleDeg=angle_deg, yawRate=0.0, steeringPressed=pressed))


def tracker(platform: str, pinion: bool = True) -> InputTracker:
  return InputTracker(CarInterface.get_non_essential_params(platform), safety_param(platform, pinion))


def measure_at(t: InputTracker, units: float, speed: float = 13.0, angle_deg: float = 60.0) -> float:
  """Give a fitted-row tracker the learned angle offset that puts its measurement at `units` (2e-5 1/m, OP sign) for
  this wheel angle and speed, and return that measurement in 1/m. The offset and roll are all that separate the two
  measurements on a fitted platform, and no real offset is this large: these tests need the distance between the
  measurements, not its cause. The panda's own measurement at 60 deg and 13 m/s is -714 units."""
  assert t.fitted_geometry is not None
  slip, steer_ratio, wheelbase = t.fitted_geometry
  k = steer_ratio * wheelbase * (1.0 - slip * speed * speed)
  t.lp = VehicleParamsView(SimpleNamespace(steerRatio=17.0, stiffnessFactor=1.0, roll=0.0,
                                           angleOffsetDeg=angle_deg + math.degrees(units / CURVATURE_TO_CAN * k)))
  return t.get_current_curvature(car_state(speed, angle_deg))


class TestPandaBandGeometry(unittest.TestCase):
  def test_python_geometry_is_the_c_row(self):
    """With the pinion source on, a fitted platform's band is centered on its fitted row, and the C table holds that
    row, so the band the Python side computes is centered where the firmware's is. Every other platform, and the yaw
    source, has no band. (The CarSpecs rows are checked against the C table in test_ford_classic_pinion.py.)"""
    self.assertTrue(EXPEDITION in FORD_PINION_FITTED_GEOMETRY)
    for name, row in FORD_PINION_FITTED_GEOMETRY.items():
      with self.subTest(platform=name):
        self.assertEqual(GEOMETRY[FORD_PINION_GEOMETRY_INDEX[name]], row)
        if name in set(CAR):
          self.assertEqual(tracker(name).panda_geometry, row)
          self.assertIsNone(tracker(name, pinion=False).panda_geometry)
    checked = 0
    for name in FORD_PINION_GEOMETRY_INDEX:
      if name in set(CAR) and name not in FORD_PINION_FITTED_GEOMETRY:
        with self.subTest(platform=name):
          self.assertIsNone(tracker(name).panda_geometry)
        checked += 1
    self.assertGreaterEqual(checked, 9)

  def test_band_constants(self):
    # the band is the firmware's, and the clipped half-width still contains the whole Python deviation clip, so
    # when the two measurements agree the clip never binds
    self.assertAlmostEqual(PINION_SHADOW_BAND, MAX_CURVATURE_ERROR_CAN_PINION / CURVATURE_TO_CAN, places=9)
    self.assertGreater(PINION_SHADOW_BAND_MARGIN, 0)
    self.assertGreaterEqual(PINION_SHADOW_BAND - PINION_SHADOW_BAND_MARGIN, CarControllerParams.CURVATURE_ERROR)

  def test_measurement_by_hand(self):
    # curvature = pinion angle [rad] / (21.12 * 3.112 * (1 + 0.000684 * v^2)), OP sign (a positive pinion angle is negative)
    t = tracker(EXPEDITION)
    for angle_deg, speed, can in ((60.0, 13.0, -714.1), (20.0, 20.0, -208.5), (-5.0, 30.0, 41.09)):
      with self.subTest(angle_deg=angle_deg, speed=speed):
        self.assertAlmostEqual(t.get_panda_curvature(car_state(speed, angle_deg)) * CURVATURE_TO_CAN, can, delta=0.1)
    self.assertAlmostEqual(t.get_panda_curvature(car_state(0.0, 60.0)) * CURVATURE_TO_CAN, -796.6, delta=0.1)  # speed floored at 0.1


E = CarControllerParams.CURVATURE_ERROR
HALF = PINION_SHADOW_BAND - PINION_SHADOW_BAND_MARGIN


class TestFittedPinionMeasurement(unittest.TestCase):
  """On a platform with a fitted row the Python side measures with that row, plus its own angle offset and roll. The
  learned steer ratio and stiffness are left out: on such a vehicle they move with the kind of driving (#52)."""
  POINTS = ((10.0, 84.0), (13.0, 60.0), (13.0, -60.0), (20.0, 20.0), (31.0, -5.0), (0.0, 30.0))

  def _learned(self, t, ratio=17.0, stiffness=1.0, offset=0.0, roll=0.0):
    t.lp = VehicleParamsView(SimpleNamespace(steerRatio=ratio, stiffnessFactor=stiffness, roll=roll, angleOffsetDeg=offset))
    t.VM.update_params(stiffness, ratio)   # as InputTracker.update does every frame

  def test_same_as_the_panda_with_no_offset_or_roll(self):
    t = tracker(EXPEDITION)
    for speed, angle_deg in self.POINTS:
      cs = car_state(speed, angle_deg)
      if speed >= 0.1:   # the panda floors its speed at 0.1 m/s
        self.assertAlmostEqual(t.get_current_curvature(cs), t.get_panda_curvature(cs), places=15)
    self.assertAlmostEqual(t.get_current_curvature(car_state(0.0, 30.0)) * CURVATURE_TO_CAN, -398.3, delta=0.1)   # 30 deg / 65.7 m

  def test_does_not_follow_the_learned_ratio_or_stiffness(self):
    t = tracker(EXPEDITION)
    for speed, angle_deg in self.POINTS:
      cs = car_state(speed, angle_deg)
      want = t.get_current_curvature(cs)
      for ratio, stiffness in ((17.0, 1.0), (18.7, 1.0), (20.3, 0.93), (30.0, 1.17), (8.5, 0.5)):
        self._learned(t, ratio, stiffness)
        self.assertEqual(t.get_current_curvature(cs), want)
      self._learned(t)

  def test_offset_and_roll_by_hand(self):
    # curvature = -(radians(angle - offset) / (21.12 * 3.112 * (1 + 0.000684 v^2)) + 9.81 * roll / (1 / -0.000684 - v^2))
    t = tracker(EXPEDITION)
    for speed, angle_deg, offset, roll, units in ((13.0, 60.0, 0.0, 0.0, -714.10), (13.0, 60.0, -1.2, 0.0, -728.38),
                                                  (13.0, 60.0, 0.0, 0.05, -714.10 + 15.04), (25.0, 20.0, 0.0, -0.03, -186.02 - 7.05)):
      with self.subTest(speed=speed, angle_deg=angle_deg, offset=offset, roll=roll):
        self._learned(t, offset=offset, roll=roll)
        self.assertAlmostEqual(t.get_current_curvature(car_state(speed, angle_deg)) * CURVATURE_TO_CAN, units, delta=0.02)

  def test_is_the_vehicle_models_arithmetic(self):
    """fitted_pinion_curvature is VehicleModel.calc_curvature with the three numbers given instead of derived: fed a
    vehicle model's own slip factor, steer ratio and wheelbase it returns what that model does."""
    VM = VehicleModel(CarInterface.get_non_essential_params("FORD_EXPLORER_MK6"))
    geometry = (calc_slip_factor(VM), VM.sR, VM.l)
    for speed, angle_deg in self.POINTS:
      for roll in (-0.08, 0.0, 0.05):
        self.assertAlmostEqual(fitted_pinion_curvature(geometry, math.radians(angle_deg), speed, roll),
                               VM.calc_curvature(math.radians(angle_deg), speed, roll), places=15)
    self.assertEqual(fitted_pinion_curvature((0.0, 17.0, 3.0), 0.0, 20.0, 0.05), 0.0)   # no slip factor: no roll term, as roll_compensation

  def test_a_platform_without_a_fitted_row_keeps_the_learned_model(self):
    name = "FORD_F_150_LIGHTNING_MK1"
    self.assertFalse(name in FORD_PINION_FITTED_GEOMETRY)
    t = tracker(name)
    self.assertIsNone(t.fitted_geometry)
    cs = car_state(13.0, 60.0)
    seen = set()
    for ratio in (15.0, 16.9, 19.0):
      self._learned(t, ratio, offset=0.4, roll=0.01)
      self.assertEqual(t.get_current_curvature(cs), -t.VM.calc_curvature(math.radians(60.0 - 0.4), 13.0, 0.01))
      seen.add(t.get_current_curvature(cs))
    self.assertEqual(len(seen), 3)

  def test_yaw_source_does_not_read_the_row(self):
    t = tracker(EXPEDITION, pinion=False)
    cs = SimpleNamespace(out=SimpleNamespace(vEgoRaw=13.0, steeringAngleDeg=60.0, yawRate=0.13, steeringPressed=False))
    self._learned(t, 20.3, offset=-2.0, roll=0.05)
    self.assertEqual(t.get_current_curvature(cs), -0.13 / 13.0)


class TestPandaBandClip(unittest.TestCase):
  def test_yaw_source_is_untouched(self):
    """With the yaw source there is no second measurement: the command comes back as it went in, the same object,
    and the measurement published as shadow is get_current_curvature's."""
    t = tracker(EXPEDITION, pinion=False)
    cs = car_state(13.0, 60.0)
    self.assertIsNone(t.panda_geometry)
    self.assertIsNone(t.get_panda_curvature(cs))
    self.assertIsNone(t.panda_band(cs))
    for kappa in (-0.02, -0.0143, 0.0, 1e-9, 0.02):
      self.assertIs(t.clip_command_to_panda_band(kappa, kappa - E, kappa + E, cs), kappa)
    self.assertEqual(t.get_shadow_of_measurement(cs), t.get_current_curvature(cs))

  def test_band(self):
    t = tracker(EXPEDITION)
    cs = car_state(13.0, 60.0)
    low, high = t.panda_band(cs)
    self.assertAlmostEqual(low, t.get_panda_curvature(cs) - HALF, places=12)
    self.assertAlmostEqual(high, t.get_panda_curvature(cs) + HALF, places=12)

  def test_command_never_leaves_the_deviation_window(self):
    """Whatever the two measurements are, the result is inside [low, high], the deviation clip's own window. Where the
    window and the panda's band overlap it is kappa moved into the overlap (and kappa itself when it is already
    there); where they do not, it is kappa unchanged. Both kinds of case occur, and kappa is moved in some."""
    t = tracker(EXPEDITION)
    seen = {"moved": 0, "kept": 0, "disjoint": 0}
    for speed in (9.6, 13.0, 20.0, 31.0):
      for angle_deg in (-90.0, -10.0, 0.0, 3.0, 45.0):
        cs = car_state(speed, angle_deg)
        p_low, p_high = t.panda_band(cs)
        center = (p_low + p_high) / 2
        for gap in (-0.006, -0.0046, -0.003, -0.0012, 0.0, 0.0007, 0.0025, 0.0046, 0.006):  # Python measurement minus the panda's
          low, high = center + gap - E, center + gap + E
          for kappa in (low, (low + high) / 2, high):
            with self.subTest(speed=speed, angle_deg=angle_deg, gap=gap, kappa=kappa):
              out = t.clip_command_to_panda_band(kappa, low, high, cs)
              self.assertGreaterEqual(out, low)
              self.assertLessEqual(out, high)
              lo, hi = max(low, p_low), min(high, p_high)
              if lo <= hi:
                self.assertGreaterEqual(out, p_low)
                self.assertLessEqual(out, p_high)
                self.assertEqual(out, min(max(kappa, lo), hi))
                seen["moved" if out != kappa else "kept"] += 1
              else:
                self.assertFalse(p_low <= kappa <= p_high)   # outside the band, and left there:
                self.assertEqual(out, kappa)                   # nothing satisfies both, the deviation clip's result stands
                seen["disjoint"] += 1
    self.assertTrue(all(seen.values()), seen)

  def test_agreeing_measurements_never_bind(self):
    """When the Python measurement is the panda's, the whole deviation window is inside the band and nothing moves."""
    t = tracker(EXPEDITION)
    for speed in (9.6, 13.0, 20.0, 31.0):
      for angle_deg in (-90.0, -10.0, 0.0, 3.0, 45.0):
        cs = car_state(speed, angle_deg)
        center = t.get_panda_curvature(cs)
        for kappa in (center - E, center, center + E):
          self.assertEqual(t.clip_command_to_panda_band(kappa, center - E, center + E, cs), kappa)

  def test_at_and_below_the_guard_speed_nothing_moves(self):
    """The panda checks the shadow only above 10 m/s; at and below PANDA_BAND_MIN_SPEED (9.5) the command is the deviation
    clip's alone, even where it is outside the panda's band."""
    t = tracker(EXPEDITION)
    for speed in (9.0, 9.4, PANDA_BAND_MIN_SPEED):
      cs = car_state(speed, 60.0)
      p_low, p_high = t.panda_band(cs)
      low, high = p_high, p_high + 2 * E   # the window starts at the band's top edge: most of it is outside the band
      for kappa in (low, (low + high) / 2, high):
        with self.subTest(speed=speed, kappa=kappa):
          self.assertEqual(t.clip_command_to_panda_band(kappa, low, high, cs), kappa)
    cs = car_state(9.6, 60.0)   # just above, the same window is narrowed to the band
    p_low, p_high = t.panda_band(cs)
    self.assertEqual(t.clip_command_to_panda_band(p_high + 2 * E, p_high, p_high + 2 * E, cs), p_high)

  def test_a_platform_without_a_fitted_row_is_untouched(self):
    """Only a platform with a fitted pinion row gets the guard; another Ford with the pinion source steers as before."""
    platform = "FORD_F_150_MK14"
    self.assertNotIn(platform, FORD_PINION_FITTED_GEOMETRY)
    t = tracker(platform)
    self.assertTrue(t.bp_pinion_curvature_enabled)
    for speed in (13.0, 31.0):
      cs = car_state(speed, 60.0)
      self.assertIsNone(t.panda_band(cs))
      for kappa in (-0.01, 0.0, 0.01):
        self.assertEqual(t.clip_command_to_panda_band(kappa, kappa - E, kappa + E, cs), kappa)

  def test_disjoint_example_from_review(self):
    """The Python measurement at -439 units, 275 from the panda's -714 and further than the two half-widths together
    (230). An unwind to zero stays where the deviation clip put it, 100 units from the Python measurement; it is not
    pulled back toward the panda's."""
    t = tracker(EXPEDITION)
    cs = car_state(13.0, 60.0)
    measured = measure_at(t, -439.25)
    self.assertAlmostEqual(measured * CURVATURE_TO_CAN, -439.25, delta=0.01)
    _, high = t.panda_band(cs)
    self.assertGreater(measured - E, high)   # the whole deviation window is past the band
    for kappa in (measured + E, measured, measured - E):   # the unwind, and the lead nearest the band: neither moves
      self.assertEqual(t.clip_command_to_panda_band(kappa, measured - E, measured + E, cs), kappa)

  def test_shadow_of_measurement(self):
    t = tracker(EXPEDITION)
    cs = car_state(13.0, 60.0)
    low, high = t.panda_band(cs)             # -844 to -584 units around the panda's -714
    self.assertEqual(t.get_shadow_of_measurement(cs), t.get_panda_curvature(cs))   # no offset or roll: the same value
    measured = measure_at(t, -775.0)         # 61 from the panda's: inside the band
    self.assertEqual(t.get_shadow_of_measurement(cs), measured)
    measure_at(t, -549.0)                    # 165 away, the windows still overlap: the band's edge
    self.assertEqual(t.get_shadow_of_measurement(cs), high)
    measured = measure_at(t, -439.25)        # 275 away, no overlap: published as it is, for the panda to judge
    self.assertEqual(t.get_shadow_of_measurement(cs), measured)
    self.assertGreater(measured, high)


MEASURED = -775.0   # units: where the strategy tests put the Python measurement, 61 from the panda's -714


def strategy(pinion: bool = True, measured_units: float | None = MEASURED, platform: str = EXPEDITION,
             speed: float = 13.0, angle_deg: float = 60.0):
  """A platform's angle strategy (the Expedition's by default) with its fitted-row pinion measurement at
  measured_units for this wheel angle and speed (measure_at); measured_units None leaves the learned inputs unset."""
  CP = CarInterface.get_non_essential_params(platform)
  bp = ClassicLateral(CP, safety_param(platform, pinion), CANPacker("ford_lincoln_base_pt"), fordcan.CanBus(CP))
  bp.angle.update_angle_params(None)
  bp.angle.high_speed_plan_blend = 0.0  # no model plan in these tests: the command is the request
  if measured_units is not None:
    measure_at(bp.angle.inputs, measured_units, speed, angle_deg)
  return bp.angle


def ticks(angle, request: float, speed: float, angle_deg: float, pressed: bool = False, frames: int = 40):
  """(kappa_cmd published, path_angle) per frame for a held request, speed and wheel angle. The yaw rate given is
  MEASURED's, so the yaw source measures here what the pinion source does in strategy()'s default."""
  yaw = -MEASURED / CURVATURE_TO_CAN * speed
  CS = SimpleNamespace(out=SimpleNamespace(vEgoRaw=speed, steeringPressed=pressed, steeringAngleDeg=angle_deg, yawRate=yaw))
  out = []
  for _ in range(frames):
    pa = angle.update_angle_strategy(SimpleNamespace(latActive=True), CS, SimpleNamespace(curvature=request)).path_angle
    out.append((angle.bp_kappa_cmd, pa))
  return out


class TestPandaBandInTheStrategy(unittest.TestCase):
  """The angle strategy itself, tick after tick: these fail if the calls in lateral_angle_ext.py are removed."""
  SPEED, ANGLE = 13.0, 60.0

  def setUp(self):
    cs = car_state(self.SPEED, self.ANGLE)
    t = tracker(EXPEDITION)
    self.measured = measure_at(t, MEASURED)       # -775 units
    self.panda = t.get_panda_curvature(cs)        # -714 units
    self.assertAlmostEqual(self.measured * CURVATURE_TO_CAN, MEASURED, delta=1e-6)
    self.assertAlmostEqual((self.panda - self.measured) * CURVATURE_TO_CAN, 61, delta=1)

  def test_lead_is_held_inside_the_panda_band(self):
    a = strategy()
    out = ticks(a, self.measured * 3, self.SPEED, self.ANGLE)   # asks for far more, the same way
    for kappa, pa in out:
      self.assertTrue(math.isfinite(pa))
      self.assertAlmostEqual(kappa, self.panda - HALF, places=12)        # the band's edge, 844 units
      self.assertGreaterEqual(kappa, self.measured - E - 1e-12)          # and still inside the deviation window
    self.assertAlmostEqual((out[-1][0] - (self.measured - E)) * CURVATURE_TO_CAN, 31, delta=1)   # moved off the deviation edge
    self.assertTrue(a.shared.bp_curvature_deviation_limited)
    self.assertGreater(abs(out[-1][1]), abs(out[0][1]))                  # the path angle still builds toward the turn

  def test_same_request_with_the_yaw_source_is_the_deviation_edge(self):
    """What this build does with the setting off: exactly the deviation clip, as before."""
    a = strategy(pinion=False)
    for kappa, _ in ticks(a, self.measured * 3, self.SPEED, self.ANGLE):
      self.assertAlmostEqual(kappa, self.measured - E, places=12)

  def test_unwind_is_not_held_back_when_inside_the_band(self):
    a = strategy()
    for kappa, _ in ticks(a, 0.0, self.SPEED, self.ANGLE):
      self.assertAlmostEqual(kappa, self.measured + E, places=12)        # 675 units: inside the band (584 to 844)

  def test_disjoint_measurements_leave_the_deviation_clip_alone(self):
    a = strategy(measured_units=-439.25)   # 275 from the panda's
    measured = a.inputs.get_current_curvature(car_state(self.SPEED, self.ANGLE))
    low, high = a.inputs.panda_band(car_state(self.SPEED, self.ANGLE))
    for request, edge in ((0.0, measured + E), (measured * 5, measured - E)):
      self.assertFalse(low <= edge <= high)   # left outside the band: the windows do not overlap
      for kappa, pa in ticks(a, request, self.SPEED, self.ANGLE, frames=10):
        self.assertTrue(math.isfinite(pa))
        self.assertAlmostEqual(kappa, edge, places=12)

  def _with_measured(self, units):
    a = strategy(measured_units=units)
    return a, a.inputs.get_current_curvature(car_state(self.SPEED, self.ANGLE))

  def test_pressed_publishes_the_measurement_inside_the_band(self):
    """Pressed, with the two measurements 165 units apart (the windows overlap): the published value is the
    measurement moved to the band's edge."""
    a, measured = self._with_measured(-549.0)
    self.assertAlmostEqual((measured - self.panda) * CURVATURE_TO_CAN, 165, delta=2)
    kappa, _ = ticks(a, 0.0, self.SPEED, self.ANGLE, pressed=True, frames=3)[-1]
    self.assertAlmostEqual(kappa, self.panda + HALF, places=12)

  def test_pressed_does_not_hide_a_large_disagreement(self):
    """Pressed, 275 units apart (no overlap): the measurement is published as it is, outside the panda's band, so a
    requesting frame cannot pass the panda's check on a value moved to meet it."""
    a, measured = self._with_measured(-439.25)
    kappa, _ = ticks(a, 0.0, self.SPEED, self.ANGLE, pressed=True, frames=3)[-1]
    self.assertEqual(kappa, measured)
    self.assertGreater(abs(kappa - self.panda), PINION_SHADOW_BAND)

  def test_the_actuator_follows_the_guarded_command(self):
    """The path angle is derived from the guarded command, not from the one before the guard: against the same
    strategy with the guard taken out, the settled path angle is smaller by the same ratio as the command."""
    request = self.measured * 3
    a = strategy()
    guarded = ticks(a, request, self.SPEED, self.ANGLE)
    b = strategy()
    b.inputs.clip_command_to_panda_band = lambda kappa, low, high, CS: kappa
    unguarded = ticks(b, request, self.SPEED, self.ANGLE)
    (kg, pg), (ku, pu) = guarded[-1], unguarded[-1]
    self.assertAlmostEqual(ku, self.measured - E, places=12)   # the deviation edge, 875 units
    self.assertAlmostEqual(kg, self.panda - HALF, places=12)   # the band's edge, 844 units
    self.assertEqual(guarded[-1], guarded[-2])                 # both settled
    self.assertEqual(unguarded[-1], unguarded[-2])
    self.assertLess(abs(pg), abs(pu))
    self.assertAlmostEqual(pg / pu, kg / ku, places=9)

  def test_guard_alone_does_not_set_the_deviation_flag(self):
    """A request inside the deviation window but outside the panda's band: the guard moves it, and the deviation flag,
    which the stall detector reads, stays clear."""
    a = strategy()
    request = self.measured - 0.0017   # 860 units: inside 675..875, outside the band's 844
    kappa, _ = ticks(a, request, self.SPEED, self.ANGLE, frames=5)[-1]
    self.assertAlmostEqual(kappa, self.panda - HALF, places=12)
    self.assertAlmostEqual((kappa - request) * CURVATURE_TO_CAN, 16, delta=1)   # moved off the request, 860 to 844
    self.assertFalse(a.shared.bp_curvature_deviation_limited)

  def test_press_and_release(self):
    """Hands off with the guard binding, a short press, then release: the published value is the guarded command,
    then the measurement, then the guarded command again, and the path angle never moves faster than its rate limit."""
    a = strategy()
    request = self.measured * 3
    out = ticks(a, request, self.SPEED, self.ANGLE, frames=20)
    out += ticks(a, request, self.SPEED, self.ANGLE, pressed=True, frames=10)   # too short for the human-turn latch
    out += ticks(a, request, self.SPEED, self.ANGLE, frames=10)
    self.assertFalse(a.angle_human_turn_active)
    for kappa, _ in out[:20] + out[30:]:
      self.assertAlmostEqual(kappa, self.panda - HALF, places=12)
    for kappa, _ in out[20:30]:
      self.assertAlmostEqual(kappa, self.measured, places=12)   # 61 units from the panda's: inside the band, published as it is
    steps = [abs(out[i + 1][1] - out[i][1]) for i in range(len(out) - 1)]
    self.assertLessEqual(max(steps), 0.055 + 1e-12)
    self.assertEqual(out[19][1], out[39][1])   # back at the same settled path angle

  def test_below_the_speed_gate_nothing_is_clipped(self):
    a = strategy()
    speed = 8.5
    request = tracker(EXPEDITION).get_current_curvature(car_state(speed, self.ANGLE)) * 1.5
    for kappa, _ in ticks(a, request, speed, self.ANGLE, frames=5):
      self.assertAlmostEqual(kappa, request, places=12)


class TestShadowOfMeasurementOnEachPath(unittest.TestCase):
  """Every path that publishes the measurement as shadow curvature (inactive, human turn, stall blip, pressed) goes
  through get_shadow_of_measurement: with the fitted row and the two measurements 165 units apart it publishes the
  band's edge, not the measurement; 275 apart (no overlap) the measurement as it is. With the yaw source, or on a
  platform without a fitted row, it is the plain measurement. These fail if any of the four call sites in
  lateral_angle_ext.py goes back to get_current_curvature."""
  SPEED = 13.0
  F150 = "FORD_F_150_MK14"

  def _cs(self, angle_deg: float, pressed: bool, yaw: float):
    return SimpleNamespace(out=SimpleNamespace(vEgoRaw=self.SPEED, steeringPressed=pressed, steeringAngleDeg=angle_deg, yawRate=yaw))

  def _run(self, a, frames: int, angle_deg: float, yaw: float, pressed: bool = False, lat_active: bool = True):
    CS = self._cs(angle_deg, pressed, yaw)
    for _ in range(frames):
      a.update_angle_strategy(SimpleNamespace(latActive=lat_active), CS, SimpleNamespace(curvature=0.0))
    return CS

  # Each drives the strategy onto its path and returns that frame's CS. The stall blip and the press run at 5 deg of
  # wheel: a hand-off blip fires only with the path angle under 0.1 rad.
  def _inactive(self, a, yaw):
    return self._run(a, 1, 60.0, yaw, lat_active=False)

  def _human_turn(self, a, yaw):
    CS = self._run(a, 65, 60.0, yaw, pressed=True)   # the press starts past 45 deg: 3 s to latch
    self.assertTrue(a.angle_human_turn_active)
    return CS

  def _stall_blip(self, a, yaw):
    self._run(a, 12, 5.0, yaw, pressed=True)          # 0.6 s of press, then the release earns the hand-off blip
    CS = self._run(a, 1, 5.0, yaw)
    self.assertTrue(a.angle_stall_blip_active)
    return CS

  def _pressed(self, a, yaw):
    CS = self._run(a, 3, 5.0, yaw, pressed=True)
    self.assertFalse(a.angle_human_turn_active)
    self.assertFalse(a.angle_stall_blip_active)
    return CS

  PATHS = (("inactive", "_inactive", 60.0), ("human turn", "_human_turn", 60.0), ("stall blip", "_stall_blip", 5.0),
           ("pressed", "_pressed", 5.0))

  @staticmethod
  def _panda_units(angle_deg: float) -> float:
    return tracker(EXPEDITION).get_panda_curvature(car_state(TestShadowOfMeasurementOnEachPath.SPEED, angle_deg)) * CURVATURE_TO_CAN

  def test_fitted_row_publishes_the_band_edge(self):
    for name, path, angle_deg in self.PATHS:
      with self.subTest(path=name):
        a = strategy(measured_units=self._panda_units(angle_deg) + 165, angle_deg=angle_deg)
        CS = getattr(self, path)(a, 0.0)
        measured, panda = a.inputs.get_current_curvature(CS), a.inputs.get_panda_curvature(CS)
        self.assertAlmostEqual((measured - panda) * CURVATURE_TO_CAN, 165, delta=0.01)
        self.assertAlmostEqual(a.bp_kappa_cmd, panda + HALF, places=12)   # 35 units short of the measurement
        self.assertGreater(abs(a.bp_kappa_cmd - measured) * CURVATURE_TO_CAN, 30)

  def test_fitted_row_disjoint_publishes_the_measurement(self):
    for name, path, angle_deg in self.PATHS:
      with self.subTest(path=name):
        a = strategy(measured_units=self._panda_units(angle_deg) + 275, angle_deg=angle_deg)
        CS = getattr(self, path)(a, 0.0)
        measured = a.inputs.get_current_curvature(CS)
        self.assertEqual(a.bp_kappa_cmd, measured)
        self.assertGreater(measured, a.inputs.panda_band(CS)[1])

  def test_yaw_source_publishes_the_measurement(self):
    for name, path, angle_deg in self.PATHS:
      with self.subTest(path=name):
        a = strategy(pinion=False, measured_units=None)
        yaw = -(self._panda_units(angle_deg) + 165) / CURVATURE_TO_CAN * self.SPEED   # where the fitted row would be limited
        CS = getattr(self, path)(a, yaw)
        self.assertIsNone(a.inputs.panda_band(CS))
        self.assertEqual(a.bp_kappa_cmd, -yaw / self.SPEED)

  def test_platform_without_a_fitted_row_publishes_the_measurement(self):
    self.assertNotIn(self.F150, FORD_PINION_FITTED_GEOMETRY)
    for name, path, _ in self.PATHS:
      with self.subTest(path=name):
        a = strategy(platform=self.F150, measured_units=None)
        a.inputs.lp = VehicleParamsView(SimpleNamespace(steerRatio=17.0, stiffnessFactor=1.0, roll=0.01, angleOffsetDeg=2.0))
        CS = getattr(self, path)(a, 0.0)
        self.assertTrue(a.inputs.bp_pinion_curvature_enabled)
        self.assertIsNone(a.inputs.panda_band(CS))
        self.assertEqual(a.bp_kappa_cmd, -a.inputs.VM.calc_curvature(math.radians(CS.out.steeringAngleDeg - 2.0), self.SPEED, 0.01))


class TestPandaBandThroughFirmware(BPFordTestCase):
  """Through libsafety: the two measurements 61 units apart at 60 deg of wheel and 13 m/s, and the command at the
  edge of the deviation window, turning further the same way."""
  CANFD = True
  PARAM_SP = safety_param(EXPEDITION)
  cnt = 0

  def _measure(self, speed: float, angle_deg: float):
    for _ in range(14):  # enough frames for the rx counter to sync and all six samples to hold this angle
      self.rx(self.stock._speed_msg(speed))
      self.rx(self.stock._speed_msg_2(speed))
      values = {"StePinComp_An_Est": angle_deg, "StePinCompAnEst_D_Qf": 3, "StePinAn_No_Cnt": self.cnt % 16}
      self.__class__.cnt += 1
      self.rx(self.stock.packer.make_can_msg_safety("SteeringPinion_Data", 0, values))

  def _accepted(self, kappa_op: float) -> bool:
    self.safety.set_controls_allowed(True)
    self.tx(self.lka_bp_status_msg(True, -kappa_op))  # the shadow rides in Ford sign
    return self.tx(self.lat(True, 0, SMALL_ANGLE, 0, 0))

  def test_lead_past_the_band(self):
    speed, angle_deg = 13.0, 60.0
    self.assertGreater(speed, CURVATURE_ERROR_MIN_SPEED)
    t = tracker(EXPEDITION)
    cs = car_state(speed, angle_deg)
    self._measure(speed, angle_deg)
    self.assertAlmostEqual(self.meas()[1], 714, delta=1)

    measured = measure_at(t, -775.0)  # 61 units from the panda's 714
    lead = measured - CarControllerParams.CURVATURE_ERROR  # the deviation clip's edge, turning further the same way
    self.assertFalse(self._accepted(lead), "the unclipped lead is outside the panda's band: this is the failure")

    self._measure(speed, angle_deg)
    clipped = t.clip_command_to_panda_band(lead, measured - E, measured + E, cs)
    self.assertAlmostEqual(-lead * CURVATURE_TO_CAN, 875, delta=0.2)
    self.assertAlmostEqual(-clipped * CURVATURE_TO_CAN, 714.1 + 130, delta=0.2)
    self.assertTrue(self._accepted(clipped))
    # the other side of the Python clip was inside the band all along and is not moved
    unwind = measured + CarControllerParams.CURVATURE_ERROR
    self.assertEqual(t.clip_command_to_panda_band(unwind, measured - E, measured + E, cs), unwind)
    self.assertTrue(self._accepted(unwind))

  def test_band_edges_are_accepted_at_any_speed(self):
    """Both edges of the band the Python side computes pass the compiled check, across speeds and wheel angles."""
    t = tracker(EXPEDITION)
    for speed in (10.5, 13.0, 20.0, 31.0):
      for angle_deg in (-120.0, -30.0, 0.0, 7.5, 60.0):
        cs = car_state(speed, angle_deg)
        if abs(t.get_panda_curvature(cs)) + PINION_SHADOW_BAND > 0.0327:  # the shadow is an int16 of 1e-6 1/m
          continue
        self._measure(speed, angle_deg)
        for edge in t.panda_band(cs):
          with self.subTest(speed=speed, angle_deg=angle_deg, edge=edge):
            self.assertTrue(self._accepted(edge))


if __name__ == "__main__":
  unittest.main()
