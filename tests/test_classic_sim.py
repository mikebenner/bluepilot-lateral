"""BluePilot's own lateral (classic/, bp-dev's) on sunnypilot's car interface behind the compiled panda (sim.py): who
steers with "Database Tuning" off and on, both modes through the panda's own check, and the angle-mode bits on
the host's own Lane_Assist_Data1."""
import unittest

from numpy import interp

from ...car import DT_CTRL
from ...car.ford.values import CAR, CarControllerParams
from ..can import fordcan_ext
from ..classic.human_turn import HUMAN_TURN_ANGLE_DEG, HUMAN_TURN_HOLD_S
from ..classic.lateral_curv_ext import MAX_LATERAL_ACCEL
from ..classic.values import BP_ANGLE_LIMITS, CURVATURE_MAX
from ..core.limits import CURVATURE_TO_CAN, STEER_DT
from ..core.values_ext import FordSafetyFlagsSP
from ..host_types import LateralController
from ..layer.lateral import CLASSIC_RESTART_HOLDOFF_FRAMES
from . import host
from .harness import EXPLORER, F150_2021, FIRMWARE, FIRMWARE_OFF, UNKNOWN

LKA_ADDR = 0x3CA
ANGLE = {"FordPrefLateralControl": 1}
GRID_SPEEDS = range(10, 34)  # m/s: from where the panda's band check starts to highway speed
GRID_LAT_ACCELS = (0.8, 1.5, 2.5)  # m/s^2: a gentle, a firm and a hard curve
# curvature mode's predicted-curvature share, published; the simulation has no model, so the request is (1 - BLEND) x the
# road's curvature, and at the higher curvatures the window around the measured curvature binds
BLEND = 0.4
PROFILE = {"custom_profile_curv": 1, "pc_blend_ratio_low_C_UI_curv": BLEND, "pc_blend_ratio_high_C_UI_curv": BLEND}
SETTLE_FRAMES = int(round(2. / STEER_DT))  # steering frames the ramp up from zero may take to reach its target: 2 s


def _target(sim, v: float, curvature: float) -> float:
  """Where curvature mode's command settles in a steady curve: the request, clamped to the window of CURVATURE_ERROR
  around the measured curvature, on CAN FD to the lateral acceleration cap, and to the signal's end of range."""
  error = CarControllerParams.CURVATURE_ERROR
  target = min(max((1 - BLEND) * curvature, curvature - error), curvature + error, CURVATURE_MAX)
  return min(target, MAX_LATERAL_ACCEL / v ** 2) if sim.canfd else target


class _NoCount:
  """A car state without steering_tx_blocked: a host whose car interface doesn't count the refused steering frames."""
  def __init__(self, CS):
    self._CS = CS

  def __getattr__(self, name):
    if name == "steering_tx_blocked":
      raise AttributeError(name)
    return getattr(self._CS, name)


def _without_the_car_states_count(sim):
  """The layer sees the car state without its count of refused steering frames (_NoCount)."""
  bp = sim.CI.CC.bp
  step_lateral = bp.step_lateral
  bp.step_lateral = lambda CC, CS, last=None: step_lateral(CC, _NoCount(CS), last)


def _sim(*args, **kwargs):
  from .sim import Sim
  return Sim(*args, **kwargs)


@unittest.skipUnless(host.NAME == "sunnypilot", "the simulation drives sunnypilot's car interface")
class TestWhoSteers(unittest.TestCase):
  def test_firmware_control_off_is_bluepilots_own_lateral_on_every_module(self):
    """Switched off by the driver: a module with a row steers by BluePilot's own lateral too, and the panda runs its check."""
    for car, module in ((CAR.FORD_F_150_MK14, F150_2021), (CAR.FORD_EXPLORER_MK6, EXPLORER), (CAR.FORD_F_150_MK14, UNKNOWN)):
      with self.subTest(car=str(car), module=module):
        sim = _sim(car, module, params=dict(FIRMWARE_OFF), path_angle=None)
        try:
          bp = sim.CI.CC.bp
          self.assertIsNotNone(bp.classic)
          self.assertFalse(bp.active)
          self.assertTrue(bp.steers)
          self.assertEqual(sim.CP_SP.safetyParam & 0x7F, FordSafetyFlagsSP.BP_LATERAL)
          self.assertEqual(bp.status().controller, LateralController.classic)
        finally:
          sim.close()

  def test_firmware_control_on_steers_a_row_and_leaves_the_rest(self):
    for module, firmware in ((F150_2021, True), (UNKNOWN, False), (None, False)):
      with self.subTest(module=module):
        sim = _sim(CAR.FORD_F_150_MK14, module, params=dict(FIRMWARE), path_angle=None)
        try:
          bp = sim.CI.CC.bp
          self.assertEqual(bp.active, firmware)
          self.assertEqual(bp.classic is None, firmware)
          self.assertEqual(bool(sim.CP_SP.safetyParam & FordSafetyFlagsSP.BP_FIRMWARE), firmware)
        finally:
          sim.close()


@unittest.skipUnless(host.NAME == "sunnypilot", "the simulation drives sunnypilot's car interface")
class TestClassicBehindThePanda(unittest.TestCase):
  def _curve(self, sim, v: float, curvature: float, steps: int = 600):
    """Engage on a straight, then a gentle curve at this speed and back, the request following the road."""
    sim.set_panda_allowed(False)
    for _ in range(50):
      sim.run(v, 0., 0., lat_active=False)
    sim.set_panda_allowed(True)
    for i in range(steps):
      k = curvature * min(1., i / 200.) if i < steps // 2 else curvature * max(0., (steps - i) / 200.)
      sim.run(v, k, k)

  def test_curvature_mode(self):
    for car, module in ((CAR.FORD_F_150_MK14, F150_2021), (CAR.FORD_EXPLORER_MK6, EXPLORER)):
      for v in (8., 20., 30.):
        with self.subTest(car=str(car), v=v):
          sim = _sim(car, module, params=dict(FIRMWARE_OFF), path_angle=None)
          try:
            self._curve(sim, v, 0.8 / v ** 2)
            refused = [f.step for f in sim.frames if not f.accepted]
            self.assertEqual(refused, [])
            self.assertTrue(any(f.mode == 1 for f in sim.frames))
          finally:
            sim.close()

  def test_angle_mode_through_the_panda(self):
    """Angle mode (FordPrefLateralControl 1): path angle does the steering, curvature held at 0, and the host's own
    Lane_Assist_Data1 carries the angle-mode bit, so the panda judges the frames by angle mode's rules."""
    for car, module in ((CAR.FORD_F_150_MK14, F150_2021), (CAR.FORD_EXPLORER_MK6, EXPLORER)):
      for v in (8., 20., 30.):
        with self.subTest(car=str(car), v=v):
          sim = _sim(car, module, params=dict(FIRMWARE_OFF), published=dict(ANGLE), path_angle=None)
          try:
            lka, path_angles = [], []
            real_apply = sim.CI.apply

            def apply(CC, CC_SP, t, real_apply=real_apply, lka=lka, path_angles=path_angles, sim=sim):
              out = real_apply(CC, CC_SP, t)
              lka.extend(dat for addr, dat, _ in out[1] if addr == LKA_ADDR)
              path_angles.append(abs(sim.CI.CC.bp.status().pathAngle))
              return out
            sim.CI.apply = apply
            self._curve(sim, v, 0.8 / v ** 2)
            self.assertTrue(sim.CI.CC.bp.classic.angle_mode)
            self.assertGreater(max(path_angles), 0.001)  # path angle steered
            self.assertEqual([f.step for f in sim.frames if not f.accepted], [])
            self.assertTrue(lka)
            self.assertTrue(all(d[fordcan_ext.BP_LKA_ANGLE_MODE_BYTE] & fordcan_ext.BP_LKA_ANGLE_MODE_MASK for d in lka))
          finally:
            sim.close()

  def _angle_mode_turn(self, car, v, curvature, switch_at=None, steps=400):
    """A steady turn in angle mode with the driving model's path on it, and a live switch to curvature mode at a step.
    Returns the refused steps and the path angle and mode at each step."""
    sim = _sim(car, None, params=dict(FIRMWARE_OFF), published=dict(ANGLE), path_angle=None)
    try:
      sim.path_curvature = curvature
      trace = []
      for i in range(steps):
        if i == switch_at:
          sim.published["FordPrefLateralControl"] = 0
        sim.run(v, curvature, curvature, lat_active=i >= 10)
        trace.append((sim.CI.CC.bp.status().pathAngle, sim.CI.CC.bp.classic.angle_mode))
      self.assertEqual(sim.lka_blocked, 0)
      self.assertTrue(any(f.mode == 1 for f in sim.frames))
      return [f.step for f in sim.frames if not f.accepted], trace
    finally:
      sim.close()

  def test_the_panda_takes_angle_modes_larger_path_angles(self):
    """Over 0.25 rad only with the angle mode bit the panda has from Lane_Assist_Data1."""
    for car in (CAR.FORD_EXPEDITION_MK4, CAR.FORD_F_150_MK14):
      for sign in (1, -1):
        with self.subTest(car=str(car), sign=sign):
          refused, trace = self._angle_mode_turn(car, 12., sign * 0.02)
          self.assertEqual(refused, [])
          self.assertGreater(abs(trace[-1][0]), 0.25)

  def test_a_live_switch_to_curvature_mode_loses_no_steering(self):
    """In a turn angle mode steers on. With a path angle over curvature mode's 0.25 rad the panda refused every frame until
    curvature mode had wound it down, over a second of steering."""
    every_phase = range(100, 115)  # of the 20 Hz steering and the 33 Hz Lane_Assist_Data1 frames
    for car, curvature, steps in ((CAR.FORD_EXPEDITION_MK4, 0.013, every_phase), (CAR.FORD_EXPEDITION_MK4, -0.013, (100,)),
                                  (CAR.FORD_EXPEDITION_MK4, 0.02, (100,)), (CAR.FORD_F_150_MK14, -0.02, (100,)),
                                  (CAR.FORD_EXPEDITION_MK4, 0.008, (100,)), (CAR.FORD_F_150_MK14, 0.008, (100,))):
      for switch_at in steps:
        with self.subTest(car=str(car), curvature=curvature, switch_at=switch_at):
          refused, trace = self._angle_mode_turn(car, 12., curvature, switch_at, steps=150)
          self.assertEqual(refused, [])
          self.assertTrue(trace[-1][1])

  def test_the_switch_never_steers_twice(self):
    """The switch comes as the turn ends, so curvature mode's request never adds to a path angle that still carries the turn."""
    for car in (CAR.FORD_EXPEDITION_MK4, CAR.FORD_F_150_MK14):
      for peak in (0.018, -0.018, 0.008):  # over and under curvature mode's 0.25 rad
        with self.subTest(car=str(car), peak=peak):
          sim = _sim(car, None, params=dict(FIRMWARE_OFF), published=dict(ANGLE), path_angle=None)
          try:
            switched_at = None
            for i in range(900):
              k = float(interp(i, [200, 500], [peak, 0.]))  # the turn ends
              sim.path_curvature = k
              if i == 100:
                sim.published["FordPrefLateralControl"] = 0
              sim.run(12., k, k, lat_active=i >= 10)
              if not sim.CI.CC.bp.classic.angle_mode:
                switched_at = switched_at or i
                self.assertLess(abs(sim.CI.CC.bp.status().pathAngle), 0.035)
            self.assertIsNotNone(switched_at)
            self.assertGreater(switched_at, 350)
            self.assertEqual([f.step for f in sim.frames if not f.accepted], [])
          finally:
            sim.close()

  def test_the_switch_does_not_wait_when_not_steering(self):
    sim = _sim(CAR.FORD_EXPEDITION_MK4, None, params=dict(FIRMWARE_OFF), published=dict(ANGLE), path_angle=None)
    try:
      for i in range(120):
        sim.run(12., 0.018, 0.018, lat_active=10 <= i < 100)
      sim.published["FordPrefLateralControl"] = 0
      sim.run(12., 0.018, 0.018, lat_active=False)
      self.assertFalse(sim.CI.CC.bp.classic.angle_mode)
    finally:
      sim.close()

  def test_firmware_control_sends_no_angle_mode_bits(self):
    sim = _sim(CAR.FORD_F_150_MK14, F150_2021, published=dict(ANGLE), path_angle=None)
    try:
      self.assertIsNone(sim.CI.CC.bp.lka_bits())
    finally:
      sim.close()

  def _drive(self, sim, v: float, curvature: float, steps: int):
    """steps 10 ms steps in a steady curve, the request following the road. Returns the steering frames the panda saw
    and, for each, the curvature commanded, in wire steps."""
    frames, commands = [], []
    for _ in range(steps):
      sent = sim.run(v, curvature, curvature)
      frames += sent
      commands += [round(sim.status.curvature * CURVATURE_TO_CAN)] * len(sent)
    return frames, commands

  def _engage_in_the_curve(self, sim, v: float, curvature: float, steps: int = 300):
    """Lateral off while the car already takes a steady curve, then on: the controller restarts from zero there.
    Returns _drive's frames and commands from the engagement on."""
    sim.set_panda_allowed(False)
    for _ in range(50):
      sim.run(v, curvature, curvature, lat_active=False)
    sim.set_panda_allowed(True)
    return self._drive(sim, v, curvature, steps)

  def _steer_into_the_curve(self, sim, v: float, curvature: float):
    """Engaged on a straight, then into a steady curve the request follows, and 1 s in it."""
    sim.set_panda_allowed(False)
    for _ in range(50):
      sim.run(v, 0., 0., lat_active=False)
    sim.set_panda_allowed(True)
    for i in range(300):
      k = curvature * min(1., i / 200.)
      sim.run(v, k, k)

  def _assert_settles(self, sim, v: float, curvature: float, commands: list[int]):
    """From SETTLE_FRAMES on, every command is the target (_target) to within two wire steps."""
    target = round(_target(sim, v, curvature) * CURVATURE_TO_CAN)
    self.assertGreater(len(commands), SETTLE_FRAMES)
    self.assertTrue(all(abs(c - target) <= 2 for c in commands[SETTLE_FRAMES:]), (target, commands))

  def test_engage_in_a_curve_across_the_grid(self):
    """Engaging while the car already takes a steady curve, 10-33 m/s at 0.8, 1.5 and 2.5 m/s^2: the panda refuses no
    frame, no frame steps further than the down table's step at that speed, and within SETTLE_FRAMES the command is at
    its target (#8)."""
    for car, module in ((CAR.FORD_F_150_MK14, F150_2021), (CAR.FORD_EXPLORER_MK6, EXPLORER)):
      for v in GRID_SPEEDS:
        for accel in GRID_LAT_ACCELS:
          with self.subTest(car=str(car), v=v, accel=accel):
            sim = _sim(car, module, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
            try:
              curvature = accel / v ** 2
              frames, commands = self._engage_in_the_curve(sim, v, curvature)
              self.assertEqual([f.step for f in frames if not f.accepted], [])
              down = interp(v, *BP_ANGLE_LIMITS.ANGLE_RATE_LIMIT_DOWN) * CURVATURE_TO_CAN
              self.assertLessEqual(max(abs(b - a) for a, b in zip([0] + commands, commands, strict=False)), down + 1)
              self._assert_settles(sim, v, curvature, commands)
            finally:
              sim.close()

  def test_engage_inside_the_window_steps_on_the_up_table(self):
    """Engaging at 30 m/s on a curve whose measured curvature is within CURVATURE_ERROR (0.002 1/m) of zero: zero is
    already inside the panda's band, so the command climbs on the up table as before #8, never further per frame."""
    v = 30.
    up = interp(v, *BP_ANGLE_LIMITS.ANGLE_RATE_LIMIT_UP) * CURVATURE_TO_CAN
    for car, module in ((CAR.FORD_F_150_MK14, F150_2021), (CAR.FORD_EXPLORER_MK6, EXPLORER)):
      for accel in (0.8, 1.5):
        with self.subTest(car=str(car), accel=accel):
          sim = _sim(car, module, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
          try:
            curvature = accel / v ** 2
            self.assertLess(curvature, CarControllerParams.CURVATURE_ERROR)
            frames, commands = self._engage_in_the_curve(sim, v, curvature)
            self.assertEqual([f.step for f in frames if not f.accepted], [])
            self.assertLessEqual(max(b - a for a, b in zip([0] + commands, commands, strict=False)), up + 1e-6)
            self._assert_settles(sim, v, curvature, commands)
          finally:
            sim.close()

  def test_held_turn_in_a_curve_across_the_grid(self):
    """Steering in a steady curve, the driver takes the wheel, winds it past 45 degrees and holds it for the latch time,
    then lets go, 10-33 m/s at 0.8, 1.5 and 2.5 m/s^2: the reset sends the inactive frame, the panda refuses no frame,
    and within SETTLE_FRAMES of the release the command is at its target (#8)."""
    for v in GRID_SPEEDS:
      for accel in GRID_LAT_ACCELS:
        with self.subTest(v=v, accel=accel):
          sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
          try:
            curvature = accel / v ** 2
            self._steer_into_the_curve(sim, v, curvature)
            sim.steering_angle, sim.steering_torque = 10., 3.  # the driver takes the wheel and winds it through the angle
            self._drive(sim, v, curvature, 20)
            sim.steering_angle = HUMAN_TURN_ANGLE_DEG + 15.
            during, _ = self._drive(sim, v, curvature, int(round((HUMAN_TURN_HOLD_S + 0.5) / DT_CTRL)))
            sim.steering_angle, sim.steering_torque = 0., 0.
            _, after = self._drive(sim, v, curvature, 300)
            self.assertEqual(during[-1].mode, 0, "no reset while the driver turned")
            self.assertEqual([f.step for f in sim.frames if not f.accepted], [])
            self._assert_settles(sim, v, curvature, after)
          finally:
            sim.close()

  def test_a_refused_frame_costs_one_frame(self):
    """A steering frame refused mid-curve (by the panda's curvature check: its last command goes to zero): it is the
    only refused frame, and within SETTLE_FRAMES the command is back at its target (#8)."""
    for v in (14., 20., 30.):
      with self.subTest(v=v):
        sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
        try:
          curvature = 1.5 / v ** 2
          self._steer_into_the_curve(sim, v, curvature)
          sim.refuse_next_steering = True
          frames, commands = self._drive(sim, v, curvature, 300)
          refused = [i for i, f in enumerate(frames) if not f.accepted]
          self.assertEqual(refused, [0])
          self.assertTrue(all(f.mode == 1 for f in frames))
          self._assert_settles(sim, v, curvature, commands[1:])
        finally:
          sim.close()

  def _restarts(self, v: float, commands: list[int]) -> list[int]:
    """The frames that start again from zero: a command no further from zero than the first step of the ramp, after one
    that was further."""
    first = interp(v, *BP_ANGLE_LIMITS.ANGLE_RATE_LIMIT_DOWN) * CURVATURE_TO_CAN + 1
    return [i for i in range(1, len(commands)) if commands[i] <= first < commands[i - 1]]

  def test_a_second_refusal_within_the_holdoff_does_not_restart_again(self):
    """Two refused frames 5 steering frames apart: one restart within the holdoff after the first (the second is left as
    before #8, refused frames until the holdoff ends); two refused frames more than the holdoff apart: two restarts, and
    those two frames are the only ones refused."""
    v = 20.
    curvature = 1.5 / v ** 2
    steps = round(STEER_DT / DT_CTRL)  # 10 ms steps per steering frame
    for gap, restarts_in_holdoff in ((5, 1), (CLASSIC_RESTART_HOLDOFF_FRAMES + 10, 1)):
      with self.subTest(gap=gap):
        sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
        try:
          self._steer_into_the_curve(sim, v, curvature)
          sim.refuse_next_steering = True
          frames, commands = self._drive(sim, v, curvature, gap * steps)
          sim.refuse_next_steering = True
          more_frames, more_commands = self._drive(sim, v, curvature, 3 * CLASSIC_RESTART_HOLDOFF_FRAMES * steps)
          frames, commands = frames + more_frames, commands + more_commands
          restarts = self._restarts(v, commands)
          self.assertEqual(restarts[0], 1)
          self.assertEqual(len([i for i in restarts if i <= CLASSIC_RESTART_HOLDOFF_FRAMES]), restarts_in_holdoff)
          if gap < CLASSIC_RESTART_HOLDOFF_FRAMES:
            self.assertFalse(frames[gap + 1].accepted)  # the second refusal is not answered
          else:
            self.assertEqual(restarts[:2], [1, gap + 1])
            self.assertEqual([i for i, f in enumerate(frames) if not f.accepted], [0, gap])
        finally:
          sim.close()

  def _refuse_next_by_path_angle(self, sim):
    """The next steering frame carries a path angle outside the panda's curvature-mode range (0.25 rad): its path angle
    check refuses it, and its curvature reference stays at that frame's curvature, not zero."""
    curv = sim.CI.CC.bp.classic.curv
    update = curv.update

    def once(*args, **kwargs):
      curv.update = update
      return update(*args, **kwargs)._replace(path_angle=0.45)
    curv.update = once

  def test_a_frame_refused_by_another_check_costs_two_frames(self):
    """A frame refused by the path angle check: the restart's first frame is refused too (the panda's reference was that
    frame's curvature), the restart once more from zero is accepted, and within SETTLE_FRAMES the command is at its
    target."""
    for v in (14., 20., 30.):
      with self.subTest(v=v):
        sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
        try:
          curvature = 1.5 / v ** 2
          self._steer_into_the_curve(sim, v, curvature)
          self._refuse_next_by_path_angle(sim)
          frames, commands = self._drive(sim, v, curvature, 300)
          self.assertEqual([i for i, f in enumerate(frames) if not f.accepted], [0, 1])
          self._assert_settles(sim, v, curvature, commands[2:])
        finally:
          sim.close()

  def test_no_third_restart_in_a_row(self):
    """The frame of the second restart in a row refused as well: no third restart, the controller carries on from its
    own last command and the panda refuses it (as before #8) until the holdoff ends."""
    v = 20.
    curvature = 1.5 / v ** 2
    steps = round(STEER_DT / DT_CTRL)  # 10 ms steps per steering frame
    sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
    try:
      self._steer_into_the_curve(sim, v, curvature)
      self._refuse_next_by_path_angle(sim)
      frames, commands = self._drive(sim, v, curvature, 2 * steps)  # the refused frame and the first restart's
      sim.refuse_next_steering = True  # the second restart's frame
      more_frames, more_commands = self._drive(sim, v, curvature, 2 * steps)
      frames, commands = frames + more_frames, commands + more_commands
      first = interp(v, *BP_ANGLE_LIMITS.ANGLE_RATE_LIMIT_DOWN) * CURVATURE_TO_CAN + 1
      self.assertEqual([f.accepted for f in frames], [False, False, False, False])
      self.assertLessEqual(commands[2], first)  # the second restart
      self.assertGreater(commands[3], first)  # no third: the ramp goes on from the second restart's frame
    finally:
      sim.close()

  def test_no_restart_without_the_car_states_count(self):
    """On a host whose car state doesn't count the refused steering frames, classic never restarts: the panda's own
    count (LateralInputs.safetyTxBlocked) also counts other messages it refused, such as a cancel press, and a cancel
    press leaves its last curvature command as it was."""
    v = 20.
    curvature = 1.5 / v ** 2
    for what in ("cancel press", "steering frame"):
      with self.subTest(refused=what):
        sim = _sim(CAR.FORD_F_150_MK14, F150_2021, params=dict(FIRMWARE_OFF), published=dict(PROFILE), path_angle=None)
        try:
          _without_the_car_states_count(sim)
          self._steer_into_the_curve(sim, v, curvature)
          if what == "cancel press":
            sim.refuse_message(0x83, bytes(8))
          else:
            sim.refuse_next_steering = True
          frames, commands = self._drive(sim, v, curvature, 300)
          self.assertEqual(self._restarts(v, commands), [])
          if what == "cancel press":
            self.assertTrue(all(f.accepted for f in frames))
        finally:
          sim.close()

  def test_engage_in_a_curve_between_14_and_18_m_s(self):
    """Engaging while the car already takes a 1.5 m/s^2 curve at 14-18 m/s, with "Database Tuning" on and no row for the
    module, for 4 s: every frame is accepted. Before #8 the controller climbed on its up table (values.BP_ANGLE_LIMITS),
    below the step the panda requires toward its band around the measured curvature (safety/classic/lateral.h, its
    relaxed delta): the first frame was refused, the panda restarted from zero while the controller kept its own last
    value, and every frame after was refused to the end of the curve. The ramp up from zero now steps on
    values.BP_RESTART_LIMITS."""
    for car in (CAR.FORD_F_150_MK14, CAR.FORD_EXPLORER_MK6):
      for v in (14., 16., 18.):
        sim = _sim(car, UNKNOWN, params=dict(FIRMWARE), path_angle=None)
        try:
          curvature = 1.5 / v ** 2
          sim.set_panda_allowed(False)
          for _ in range(50):
            sim.run(v, curvature, curvature, lat_active=False)
          sim.set_panda_allowed(True)
          for _ in range(400):
            sim.run(v, curvature, curvature)
          self.assertEqual([f.step for f in sim.frames if not f.accepted], [])
        finally:
          sim.close()


if __name__ == "__main__":
  unittest.main()
