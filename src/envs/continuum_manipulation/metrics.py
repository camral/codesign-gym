"""Per-actuator work and task scores, without a hardware penalty."""

import numpy as np


class Metrics:
    def __init__(self, count):
        self.positive_work = np.zeros(count)
        self.absorbed_work = np.zeros(count)
        self.peak_tension = np.zeros(count)
        self.peak_contact_force = np.zeros(count)
        self.contact_impulse = np.zeros(count)
        self.slip_during_hold = np.zeros(count)
        self.peak_arm_torque = np.zeros((count, 7))
        self.arm_saturation_time = np.zeros((count, 7))
        self.arm_limit_violation = np.zeros((count, 7))

    def reset(self, mask):
        for value in vars(self).values():
            value[mask] = 0

    def advance(self, lane, powers, dt, tension, contact_force):
        powers = np.asarray(powers)
        self.positive_work[lane] += np.maximum(powers, 0).sum() * dt
        self.absorbed_work[lane] += np.maximum(-powers, 0).sum() * dt
        self.peak_tension[lane] = max(self.peak_tension[lane], np.max(tension, initial=0))
        self.peak_contact_force[lane] = max(self.peak_contact_force[lane], contact_force)
        self.contact_impulse[lane] += contact_force * dt

    def score(self, tasks, objective):
        work = self.positive_work / (objective.work_reference + self.positive_work)
        successful = (
            1
            - objective.time_weight * tasks.completion_time / tasks.config.horizon
            - objective.work_weight * work
        )
        return np.where(tasks.success, successful, objective.failure_score)


def material_metrics(design, density):
    volumes = np.array(
        [
            np.pi
            * s.length
            * (s.radius_start**2 + s.radius_start * s.radius_end + s.radius_end**2)
            / 3
            for s in design.segments
        ]
    )
    rigid = np.array([s.rigid for s in design.segments])
    return {
        "soft_volume": float(volumes[~rigid].sum()),
        "rigid_volume": float(volumes[rigid].sum()),
        "backbone_mass": float(volumes.sum() * density),
        "tendon_count": len(design.tendons),
        "rigid_segment_count": int(rigid.sum()),
        "passive_joint_count": sum(s.connection != "fixed" for s in design.segments),
    }
