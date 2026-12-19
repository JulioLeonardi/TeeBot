"""
Canonical feature column order.

Rule:
- Any training/scoring model must consume features in this exact order.
- Add new features only at the END to preserve compatibility.
"""

# Club-path (legacy-compatible) + Pose-derived (new, appended)
FEATURE_COLUMNS = [
    # ---- legacy / club-head-path features ----
    "fps", "w", "h",
    "duration_s",
    "total_path_h",
    "horiz_range_h",
    "vert_range_h",
    "apex_height_h",
    "mean_speed_hps",
    "peak_speed_hps",
    "frames",
    "speed_bias_peak_over_mean",
    "exit_heading_std_postimpact",
    "frames_address",
    "frames_backswing",
    "frames_top",
    "frames_downswing",
    "frames_follow",
    "tempo_ratio_bd",
    "pause_top_s",

    # ---- pose-derived (appended) ----
    "pose_visible_frac",
    "hip_sway_x_w",                  # lateral hip-center sway (std), normalized by width
    "hip_sway_y_h",                  # vertical hip-center sway (std), normalized by height
    "shoulder_sway_x_w",             # lateral shoulder-center sway (std), normalized by width
    # NOTE: the three angle features below are 2D image-plane angles, not body rotations.
    # Names are kept for model compatibility; see src/analysis/metrics.py for labelled 2D measurements.
    "spine_angle_change_deg",        # change in hip->shoulder line angle in the image, Address->Impact (deg)
    "pelvis_tilt_change_deg",        # change in hip-to-hip line angle in the image, Address->Impact (deg)
    "shoulder_turn_change_deg",      # change in shoulder-to-shoulder line angle in the image (deg); NOT shoulder turn
    "head_stability_x_w",            # nose x std, normalized by width (if visible)
    "head_stability_y_h",            # nose y std, normalized by height (if visible)
]
