import math
import unittest

import numpy as np

from src.analysis.metrics import NOT_MEASURED, compute_metrics, infer_view, summary
from src.dataio.keypoints import N_BODY, N_CLUB, BodyKpt as B, ClubKpt as C
from src.dataio.seq_v2 import PointState, PointTrack, SeqMeta, SwingSeqV2

N = 12
EV = {"address": 0, "takeaway": 3, "backswing": 4, "top": 5, "downswing": 6, "impact": 8, "finish": 9}
BH = 600.0  # nose/ears at y=100, ankles at y=700


def _deg(a):
    return math.radians(a)


def skeleton(view: str):
    """Static golfer. Face-on: wide shoulders/hips, target to image left (lead = L for a right-hander)."""
    if view == "face_on":
        pts = {B.NOSE: (640, 100), B.L_EAR: (625, 100), B.R_EAR: (655, 100),
               B.L_SHOULDER: (580, 250), B.R_SHOULDER: (700, 250), B.L_ELBOW: (590, 350), B.R_ELBOW: (690, 350),
               B.L_WRIST: (630, 450), B.R_WRIST: (650, 450), B.L_HIP: (600, 450), B.R_HIP: (680, 450),
               B.L_KNEE: (590, 580), B.R_KNEE: (690, 580), B.L_ANKLE: (580, 700), B.R_ANKLE: (700, 700)}
    else:  # down the line: shoulders and hips overlap, ball to image right
        pts = {B.NOSE: (700, 100), B.L_EAR: (690, 100), B.R_EAR: (685, 100),
               B.L_SHOULDER: (660, 250), B.R_SHOULDER: (650, 250), B.L_ELBOW: (690, 350), B.R_ELBOW: (685, 350),
               B.L_WRIST: (720, 450), B.R_WRIST: (715, 450), B.L_HIP: (560, 450), B.R_HIP: (552, 450),
               B.L_KNEE: (600, 580), B.R_KNEE: (595, 580), B.L_ANKLE: (580, 700), B.R_ANKLE: (575, 700)}
    return pts


def build(view="down_the_line", *, overrides=None, club=None, handedness="right", state_over=None, ev_conf=1.0):
    base = skeleton(view)
    body = np.full((N, N_BODY, 2), np.nan, np.float32)
    for i in range(N):
        for k, p in base.items():
            body[i, k] = p
    for (i, k), p in (overrides or {}).items():
        body[i, k] = p
    cl = np.full((N, N_CLUB, 2), np.nan, np.float32)
    for (i, k), p in (club or {}).items():
        cl[i, k] = p

    def trk(xy):
        st = np.where(np.isfinite(xy).all(-1), PointState.SMOOTHED, PointState.MISSING).astype(np.uint8)
        return PointTrack(xy=xy, conf=np.full(xy.shape[:2], 0.9, np.float32), state=st, xy_filt=xy.copy())

    seq = SwingSeqV2(meta=SeqMeta(fps=30.0, w=1280, h=720, handedness=handedness),
                     frame_idx=np.arange(N), t_ms=np.arange(N) * 100.0, body=trk(body), club=trk(cl))
    for (i, k), s in (state_over or {}).items():
        seq.body.state[i, k] = s
    events = {"available": True, "segment": [0, N - 1],
              "events": {k: {"frame": f, "confidence": ev_conf} for k, f in EV.items()}}
    return seq, events


def shaft(grip, angle_deg, length=300.0, head_side=+1, up_from_head=True):
    """Club points with the shaft at `angle_deg` from horizontal. Head on +x side of grip by default."""
    gx, gy = grip
    dx, dy = length * math.cos(_deg(angle_deg)), length * math.sin(_deg(angle_deg))
    head = (gx + head_side * dx, gy + dy) if up_from_head else (gx + head_side * dx, gy - dy)
    return {C.GRIP_END: grip, C.HEAD_HEEL: (head[0] - 5, head[1]), C.HEAD_TOE: (head[0] + 5, head[1])}


def with_frames(points, frames):
    return {(i, k): p for i in frames for k, p in points.items()}


class TestView(unittest.TestCase):
    def test_views(self):
        self.assertEqual(infer_view(*build("face_on"))["view"], "face_on")
        self.assertEqual(infer_view(*build("down_the_line"))["view"], "down_the_line")
        mid = {(i, k): p for i in range(N) for k, p in
               {B.L_SHOULDER: (600, 250), B.R_SHOULDER: (680, 250), B.L_HIP: (605, 450), B.R_HIP: (675, 450)}.items()}
        self.assertEqual(infer_view(*build("face_on", overrides=mid))["view"], "unknown")

    def test_given_view_overrides(self):
        seq, ev = build("face_on")
        self.assertEqual(compute_metrics(seq, ev, view="down_the_line")["view"]["view"], "down_the_line")


class TestDownTheLine(unittest.TestCase):
    def test_pelvis_and_head_toward_ball(self):
        club = with_frames(shaft((720, 450), 60), range(N))          # head to the right -> ball is +x
        o = {(8, B.L_HIP): (590, 450), (8, B.R_HIP): (582, 450)}       # pelvis +30 px at impact
        o.update({(8, B.L_EAR): (690, 130), (8, B.R_EAR): (685, 130)})  # head down 30 px
        m = compute_metrics(*build(overrides=o, club=club))["metrics"]
        self.assertAlmostEqual(m["pelvis_toward_ball_impact_bh"]["value"], 30 / BH, places=3)
        self.assertAlmostEqual(m["head_toward_ball_impact_bh"]["value"], 0.0, places=3)
        self.assertAlmostEqual(m["head_vertical_impact_bh"]["value"], -30 / BH, places=3)

    def test_ball_direction_follows_camera_side(self):
        club = with_frames(shaft((600, 450), 60, head_side=-1), range(N))  # clubhead at x=450: ball LEFT of the pelvis
        o = {(8, B.L_HIP): (530, 450), (8, B.R_HIP): (522, 450)}             # pelvis -30 px = toward ball
        m = compute_metrics(*build(overrides=o, club=club))["metrics"]
        self.assertAlmostEqual(m["pelvis_toward_ball_impact_bh"]["value"], 30 / BH, places=3)

    def test_forward_bend(self):
        torso = 200.0
        def torso_pts(angle):
            pel = np.array([556.0, 450.0])
            neck = pel + torso * np.array([math.sin(_deg(angle)), -math.cos(_deg(angle))])
            return {B.L_SHOULDER: tuple(neck + [5, 0]), B.R_SHOULDER: tuple(neck - [5, 0])}
        o = with_frames(torso_pts(40), range(N))
        o.update(with_frames(torso_pts(35), [8]))
        m = compute_metrics(*build(overrides=o))["metrics"]
        self.assertAlmostEqual(m["torso_forward_bend_address_deg"]["value"], 40.0, places=2)
        self.assertAlmostEqual(m["torso_forward_bend_change_impact_deg"]["value"], -5.0, places=2)

    def test_p6_steepness_is_orientation_free(self):
        club = with_frames(shaft((720, 450), 50), range(N))
        club.update(with_frames(shaft((720, 460), 40, head_side=-1, up_from_head=False), [7]))  # P6: head up behind
        o = {(6, B.L_WRIST): (720, 300), (6, B.R_WRIST): (715, 300),   # frame 6: hands still above the hips
             (7, B.L_WRIST): (720, 460), (7, B.R_WRIST): (715, 460)}   # frame 7 (P6): hands at/below hip height
        m = compute_metrics(*build(overrides=o, club=club))["metrics"]
        self.assertAlmostEqual(m["p6_shaft_steepness_vs_address_deg"]["value"], -10.0, places=2)

    def test_hands_vs_shaft_plane_and_steepness_change(self):
        club = with_frames(shaft((720, 450), 60), range(N))
        club.update(with_frames(shaft((720, 450), 66), [8]))
        o = {(5, B.L_WRIST): (720, 300), (5, B.R_WRIST): (720, 300)}
        m = compute_metrics(*build(overrides=o, club=club))["metrics"]
        self.assertAlmostEqual(m["shaft_steepness_change_impact_deg"]["value"], 6.0, places=2)
        # hands straight up 150 px from a point on a 60-deg line: distance = 150 * cos(60)
        self.assertAlmostEqual(m["hands_above_shaft_plane_top_bh"]["value"], 150 * math.cos(_deg(60)) / BH, places=3)

    def test_face_on_only_metrics_skipped_and_3d_listed(self):
        r = compute_metrics(*build())
        self.assertIn("forward_shaft_lean_impact_deg", r["skipped"])
        self.assertIn("lead_arm_angle_top_deg", r["skipped"])
        self.assertIn("face_on", r["skipped"]["forward_shaft_lean_impact_deg"])
        self.assertEqual(set(r["not_measured"]), set(NOT_MEASURED))
        self.assertIn("shoulder_turn_deg", summary(r)["not_measured"])


class TestFaceOn(unittest.TestCase):
    def test_lead_arm_uses_handedness(self):
        # right-handed: lead = left arm; bend the left elbow to 150 deg at the top
        s, e = np.array([580.0, 250.0]), np.array([580.0, 350.0])
        w = e + 100 * np.array([math.sin(_deg(30)), math.cos(_deg(30))])
        o = {(5, B.L_SHOULDER): tuple(s), (5, B.L_ELBOW): tuple(e), (5, B.L_WRIST): tuple(w)}
        m = compute_metrics(*build("face_on", overrides=o))["metrics"]
        self.assertAlmostEqual(m["lead_arm_angle_top_deg"]["value"], 150.0, places=2)
        m_left = compute_metrics(*build("face_on", overrides=o, handedness="left"))["metrics"]
        self.assertNotAlmostEqual(m_left["lead_arm_angle_top_deg"]["value"], 150.0, places=1)

    def test_forward_shaft_lean_and_spine_tilt(self):
        # target is image-left (lead shoulder x < trail shoulder x). Grip 10 deg ahead (left) of the head.
        L = 300.0
        head = np.array([640.0, 700.0])
        grip = head + L * np.array([-math.sin(_deg(10)), -math.cos(_deg(10))])
        club = {(8, C.GRIP_END): tuple(grip), (8, C.HEAD_HEEL): tuple(head - [5, 0]), (8, C.HEAD_TOE): tuple(head + [5, 0])}
        # spine tilted 8 deg away from target (to the right) at address
        pel = np.array([640.0, 450.0])
        neck = pel + 200 * np.array([math.sin(_deg(8)), -math.cos(_deg(8))])
        o = with_frames({B.L_SHOULDER: tuple(neck - [60, 0]), B.R_SHOULDER: tuple(neck + [60, 0])}, range(N))
        m = compute_metrics(*build("face_on", overrides=o, club=club))["metrics"]
        self.assertAlmostEqual(m["forward_shaft_lean_impact_deg"]["value"], 10.0, places=2)
        self.assertAlmostEqual(m["spine_tilt_address_deg"]["value"], 8.0, places=2)

    def test_lateral_motion_and_finish(self):
        o = {(8, B.L_HIP): (570, 450), (8, B.R_HIP): (650, 450)}               # pelvis 30 px toward target (left)
        o.update(with_frames({B.L_HIP: (540, 450), B.R_HIP: (620, 450)}, range(9, N)))  # finish: pelvis mid 580 = lead ankle x
        m = compute_metrics(*build("face_on", overrides=o))["metrics"]
        self.assertAlmostEqual(m["pelvis_toward_target_impact_bh"]["value"], 30 / BH, places=3)
        self.assertAlmostEqual(m["finish_pelvis_over_lead_foot_bh"]["value"], 0.0, places=3)
        self.assertAlmostEqual(m["finish_stability_bh_s"]["value"], 0.0, places=6)
        self.assertIn("pelvis_toward_ball_impact_bh", compute_metrics(*build("face_on"))["skipped"])


class TestTempoAndReliability(unittest.TestCase):
    def test_tempo(self):
        m = compute_metrics(*build())["metrics"]
        self.assertEqual(m["tempo_backswing_ms"]["value"], 200.0)
        self.assertEqual(m["tempo_downswing_ms"]["value"], 300.0)
        self.assertAlmostEqual(m["tempo_ratio"]["value"], 2 / 3, places=3)

    def test_reliability_from_states_and_event_confidence(self):
        so = {(8, B.L_EAR): PointState.INTERPOLATED}
        r = compute_metrics(*build(state_over=so, ev_conf=0.8))["metrics"]
        self.assertAlmostEqual(r["head_vertical_impact_bh"]["reliability"], 0.5 * 0.8, places=3)
        self.assertAlmostEqual(r["tempo_ratio"]["reliability"], 0.8, places=3)

    def test_missing_points_are_skipped_not_guessed(self):
        seq, ev = build()
        r = compute_metrics(seq, ev)
        self.assertIn("p6_shaft_steepness_vs_address_deg", r["skipped"])  # no club at all
        self.assertNotIn("p6_shaft_steepness_vs_address_deg", r["metrics"])

    def test_no_events(self):
        seq, _ = build()
        r = compute_metrics(seq, {"available": False})
        self.assertEqual(r["metrics"], {})
        self.assertEqual(len(r["skipped"]), 18)


if __name__ == "__main__":
    unittest.main()
