"""Tyre load estimation from acceleration + static vehicle parameters.

Uses weight transfer model:
  F_static = m * g * weight_ratio / 2
  dF_longitudinal = m * ax * h_cog / wheelbase
  dF_lateral = m * ay * h_cog / track_width

Vehicle parameters from mproj DynamicsCustomData (MA Formula 4):
  mass = 550 kg
  CoG = (90.21, 0, 15) cm -> (0.9021, 0, 0.15) m
  wheelbase = 2.35 m (front axle at 235cm, rear at 0)
  track_width_front = 1.474 m
  track_width_rear = 1.463 m
"""

import numpy as np

# MA Formula 4 defaults (from mproj)
DEFAULT_MASS = 550.0           # kg
DEFAULT_COG_X = 0.9021         # m from rear axle
DEFAULT_COG_Z = 0.15           # m height
DEFAULT_WHEELBASE = 2.35       # m
DEFAULT_TRACK_WIDTH_F = 1.474  # m
DEFAULT_TRACK_WIDTH_R = 1.463  # m
G = 9.81                       # m/s^2


class TyreLoadEstimator:
    """Estimate per-wheel vertical load from body-frame acceleration."""

    def __init__(self, mass=DEFAULT_MASS, cog_x=DEFAULT_COG_X,
                 cog_z=DEFAULT_COG_Z, wheelbase=DEFAULT_WHEELBASE,
                 track_width_f=DEFAULT_TRACK_WIDTH_F,
                 track_width_r=DEFAULT_TRACK_WIDTH_R):
        self.mass = mass
        self.cog_x = cog_x      # distance from rear axle
        self.cog_z = cog_z      # height above ground
        self.wheelbase = wheelbase
        self.tw_f = track_width_f
        self.tw_r = track_width_r

        # Static weight distribution
        self.rear_ratio = cog_x / wheelbase      # ~0.384
        self.front_ratio = 1.0 - self.rear_ratio  # ~0.616

        # Static loads (N)
        self.f_static_front = mass * G * self.front_ratio / 2
        self.f_static_rear = mass * G * self.rear_ratio / 2

    def estimate(self, ax, ay):
        """Estimate 4-wheel loads from body-frame acceleration.

        Args:
            ax: longitudinal acceleration (m/s^2, positive = forward)
            ay: lateral acceleration (m/s^2, positive = left)

        Returns:
            (fl, fr, rl, rr) in Newtons.
            fl = front-left, fr = front-right, rl = rear-left, rr = rear-right.
        """
        m, h, wb = self.mass, self.cog_z, self.wheelbase

        # Longitudinal transfer: braking (+ax) shifts weight forward
        df_long = m * ax * h / wb

        # Lateral transfer: left turn (+ay) shifts weight to right
        df_lat_f = m * ay * h / self.tw_f
        df_lat_r = m * ay * h / self.tw_r

        fl = self.f_static_front + df_long / 2 - df_lat_f / 2
        fr = self.f_static_front + df_long / 2 + df_lat_f / 2
        rl = self.f_static_rear - df_long / 2 - df_lat_r / 2
        rr = self.f_static_rear - df_long / 2 + df_lat_r / 2

        # Clamp to non-negative (wheel can't pull the ground)
        return max(0.0, fl), max(0.0, fr), max(0.0, rl), max(0.0, rr)

    def estimate_batch(self, ax_arr, ay_arr):
        """Vectorized estimation for N samples.

        Args:
            ax_arr, ay_arr: (N,) arrays

        Returns:
            (N, 4) array [fl, fr, rl, rr]
        """
        m, h, wb = self.mass, self.cog_z, self.wheelbase
        ax = np.asarray(ax_arr)
        ay = np.asarray(ay_arr)

        df_long = m * ax * h / wb
        df_lat_f = m * ay * h / self.tw_f
        df_lat_r = m * ay * h / self.tw_r

        fl = self.f_static_front + df_long / 2 - df_lat_f / 2
        fr = self.f_static_front + df_long / 2 + df_lat_f / 2
        rl = self.f_static_rear - df_long / 2 - df_lat_r / 2
        rr = self.f_static_rear - df_long / 2 + df_lat_r / 2

        result = np.column_stack([fl, fr, rl, rr])
        return np.maximum(result, 0.0)
