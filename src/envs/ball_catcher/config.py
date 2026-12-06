"""Presets for the BallCatcher co-design environment.

Each preset is a kwargs dict for :class:`codesign_env.BallCatcherCoDesignEnv`,
selected by ``setup=`` in ``registration.build_vec``, and overrides the class
defaults. The three share the robot and differ only in the throw (see the
README's "Throw Parameters"):

* ``pitch``                  -- arrival mode: the ball crosses a broad, low band at a set time.
* ``arc``                    -- speed mode: farther and lofted, with moderate spread.
* ``fielding``               -- speed mode: distant and high, with a wide spread in speed.
* ``overhead``               -- speed mode: tight overhead lob above undeformed Rocky's reach in a bounded field.
* ``spread``                 -- speed mode: heavily randomized overhead lob (wide target sphere and speed spread).
* ``overhead_perturb``       -- overhead lob combined with periodic 700 N horizontal base pushes.
* ``overhead_perturb_spread``-- combined overhead lob, wide randomization, and 700 N horizontal base pushes.
"""

from __future__ import annotations

PITCH = dict(
    pitch_to=[0.4648899, 0.2, 1.5],
    pitch_arrival_time=0.4,
    pitch_arrival_spread=0.025,
    pitch_target_half_widths=[0.0, 1.5, 0.15],
)

ARC = dict(
    pitch_to=[0.4648899, 0.2, 5.5],
    pitch_to_radius=0.5,
    pitch_vel=14.0,
    pitch_vel_spread=0.5,
)

FIELDING = dict(
    pitch_to=[0, 0, 4.5],
    pitch_to_radius=1.0,
    pitch_vel=15.0,
    pitch_vel_spread=2.0,
)

OVERHEAD = dict(
    pitch_from=[4.0, 0.5, 2.0],
    pitch_to=[0.0, 0.5, 7.0],
    pitch_to_radius=0.5,
    pitch_vel=8.5,
    pitch_vel_spread=0.0,
    field_pos=[2.0, 0.0, 3.75],
    field_size=[3.0, 3.0, 2.25],
)

SPREAD = dict(
    pitch_from=[5.0, 0.5, 2.0],
    pitch_to=[0.0, 0, 6.0],
    pitch_to_radius=3,
    pitch_vel=9.5,
    pitch_vel_spread=1.5,
    field_pos=[2.5, 0.0, 3.75],
    field_size=[3.5, 3.5, 2.25],
)

OVERHEAD_PERTURB = dict(
    pitch_from=[4.0, 0.5, 2.0],
    pitch_to=[0.0, 0.5, 7.0],
    pitch_to_radius=0.5,
    pitch_vel=8.5,
    pitch_vel_spread=0.0,
    field_pos=[2.0, 0.0, 3.25],
    field_size=[3.0, 3.0, 2.75],
    force_mag=700.0,
    force_every=20,
    force_hold=4,
    goal_dwell_steps=40,
)

OVERHEAD_PERTURB_SPREAD = dict(
    pitch_from=[4.0, 0.5, 2.0],
    pitch_to=[0.0, 0.5, 7.5],
    pitch_to_radius=2.0,
    pitch_vel=8.5,
    pitch_vel_spread=1.0,
    field_pos=[2.0, 0.0, 3.5],
    field_size=[3.0, 3.5, 2.75],
    force_mag=700.0,
    force_every=20,
    force_hold=4,
    goal_dwell_steps=40,
)

PRESETS = {
    "pitch": PITCH,
    "arc": ARC,
    "fielding": FIELDING,
    "overhead": OVERHEAD,
    "spread": SPREAD,
    "overhead_perturb": OVERHEAD_PERTURB,
    "overhead_perturb_spread": OVERHEAD_PERTURB_SPREAD,
}
