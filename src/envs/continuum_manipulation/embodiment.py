"""Fixed-shape design schema with coupled routing and connection validation."""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .config import Config
from .morphology import Design, Segment, Tendon


@dataclass(frozen=True)
class Decoded:
    design: Design
    slots: tuple[int, ...]
    tendon_slots: tuple[int, ...]
    sensors: tuple[tuple[int, int, float], ...]  # sensor slot, active segment, fraction
    key: str


def embodiment_space(config: Config):
    m = config.morphology
    s, t, k = m.slots, m.tendon_capacity, m.sensor_capacity

    def ints(high, shape):
        return spaces.Box(0, high, shape, np.int32)

    def floats(high, shape, low=0):
        return spaces.Box(low, high, shape, np.float64)

    return spaces.Dict(
        {
            "segment_kind": ints(2, (s,)),
            "section_kind": ints(2, (s,)),  # circular, rectangular, elliptical
            "section_aspect_ratio": floats(4, (s,)),
            "connection_kind": ints(1, (s,)),
            "connection_axis": ints(2, (s,)),
            "segment_length": floats(max(m.max_soft_length, m.max_rigid_length), (s,)),
            "segment_radius_start": floats(m.max_radius, (s,)),
            "segment_radius_end": floats(m.max_radius, (s,)),
            "soft_young_modulus": floats(m.max_modulus, (s,)),
            "tendon_active": ints(1, (t,)),
            "tendon_start_boundary": ints(s, (t,)),
            "tendon_end_boundary": ints(s, (t,)),
            "tendon_route_start": floats(m.max_radius, (t, 2), -m.max_radius),
            "tendon_route_end": floats(m.max_radius, (t, 2), -m.max_radius),
            "sensor_active": ints(1, (k,)),
            "sensor_segment": ints(s - 1, (k,)),
            "sensor_fraction": floats(1, (k,)),
        }
    )


def base_embodiment(config: Config):
    space = embodiment_space(config)
    e = {key: np.zeros(leaf.shape, dtype=leaf.dtype) for key, leaf in space.spaces.items()}
    m = config.morphology
    for i in range(m.soft_modules):
        s = 2 * i + 1
        e["segment_kind"][s] = 1
        e["section_aspect_ratio"][s] = 1
        e["segment_length"][s] = min(0.10, m.max_length / m.soft_modules, m.max_soft_length)
        e["segment_radius_start"][s] = np.clip(0.012, m.min_radius, m.max_radius)
        e["segment_radius_end"][s] = np.clip(0.010, m.min_radius, m.max_radius)
        e["soft_young_modulus"][s] = np.clip(1e6, m.min_modulus, m.max_modulus)
    n = min(m.tendon_capacity, 4 * m.soft_modules)
    for i in range(n):
        segment = min(i // 4, m.soft_modules - 1)
        angle = (i % 4) * np.pi / 2
        offset = (
            0.6
            * e["segment_radius_end"][2 * segment + 1]
            * np.array([np.cos(angle), np.sin(angle)])
        )
        e["tendon_active"][i] = 1
        e["tendon_start_boundary"][i] = segment
        e["tendon_end_boundary"][i] = segment + 1
        e["tendon_route_start"][i] = e["tendon_route_end"][i] = offset
    if config.observation.mode == "pose_sensors":
        for i in range(min(m.sensor_capacity, m.soft_modules)):
            e["sensor_active"][i] = 1
            e["sensor_segment"][i] = 2 * i + 1
            e["sensor_fraction"][i] = 0.9
    return e


def decode(value, config: Config) -> Decoded:
    space, m = embodiment_space(config), config.morphology
    if not isinstance(value, dict) or set(value) != set(space.spaces):
        raise ValueError("design keys do not match the embodiment schema")
    e = {}
    for key, leaf in space.spaces.items():
        a = np.asarray(value[key])
        if (
            a.shape != leaf.shape
            or not np.issubdtype(a.dtype, np.number)
            or np.iscomplexobj(a)
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"expected schema shape and finite real values: {key}")
        if np.issubdtype(leaf.dtype, np.integer) and not np.equal(a, np.floor(a)).all():
            raise ValueError(f"noninteger values: {key}")
        if (a < leaf.low).any() or (a > leaf.high).any():
            raise ValueError(f"out of bounds: {key}")
        e[key] = a.astype(leaf.dtype)
    kinds = e["segment_kind"]
    if (kinds[1::2] != 1).any() or not np.isin(kinds[::2], [0, 2]).all():
        raise ValueError("soft module slots are mandatory; insertion slots are rigid or unused")
    slots = tuple(map(int, np.flatnonzero(kinds)))
    segments = []
    for slot in range(m.slots):
        kind = kinds[slot]
        if kind == 0:
            if any(
                e[key][slot] != 0
                for key in (
                    "section_kind",
                    "section_aspect_ratio",
                    "connection_kind",
                    "connection_axis",
                    "segment_length",
                    "segment_radius_start",
                    "segment_radius_end",
                    "soft_young_modulus",
                )
            ):
                raise ValueError("unused segment fields must be zero")
            continue
        length, r0, r1, modulus = (
            float(e[key][slot])
            for key in (
                "segment_length",
                "segment_radius_start",
                "segment_radius_end",
                "soft_young_modulus",
            )
        )
        if not 0 < length <= (m.max_soft_length if kind == 1 else m.max_rigid_length):
            raise ValueError("invalid active segment length")
        if min(r0, r1) < m.min_radius:
            raise ValueError("active radius below physical bound")
        if (
            kind == 1
            and not m.min_modulus <= modulus <= m.max_modulus
            or kind == 2
            and modulus != 0
        ):
            raise ValueError("invalid modulus for segment kind")
        section = ("circular", "rectangular", "elliptical")[int(e["section_kind"][slot])]
        aspect = float(e["section_aspect_ratio"][slot])
        if not 0.25 <= aspect <= 4 or (section == "circular" and aspect != 1):
            raise ValueError("invalid section aspect ratio")
        if min(r0, r1) * aspect < m.min_radius or max(r0, r1) * aspect > m.max_radius:
            raise ValueError("secondary section dimension outside physical bounds")
        connection = int(e["connection_kind"][slot])
        axis = int(e["connection_axis"][slot])
        if (not segments and connection) or (not connection and axis):
            raise ValueError("root/fixed connection must use canonical fixed fields")
        segments.append(
            Segment(
                length,
                r0,
                r1,
                modulus if kind == 1 else m.min_modulus,
                kind == 2,
                "revolute_" + "xyz"[axis] if connection else "fixed",
                section,
                aspect,
            )
        )
    if sum(s.length for s in segments) > m.max_length:
        raise ValueError("backbone exceeds maximum length")
    tendon_slots = tuple(map(int, np.flatnonzero(e["tendon_active"])))
    tendons = []
    starts = np.r_[0.0, np.cumsum([s.length for s in segments])]
    for i in range(m.tendon_capacity):
        if not e["tendon_active"][i]:
            if any(
                np.any(e[key][i] != 0)
                for key in (
                    "tendon_start_boundary",
                    "tendon_end_boundary",
                    "tendon_route_start",
                    "tendon_route_end",
                )
            ):
                raise ValueError("unused tendon fields must be zero")
            continue
        a, b = int(e["tendon_start_boundary"][i]), int(e["tendon_end_boundary"][i])
        if not 0 <= a < b <= len(segments):
            raise ValueError("invalid tendon boundary")
        offset, end = e["tendon_route_start"][i], e["tendon_route_end"][i]
        span = starts[b] - starts[a]
        if np.hypot(span, np.linalg.norm(end - offset)) < m.min_tendon_reference_length:
            raise ValueError("tendon path below configured minimum")
        for j in range(a, b):
            for u, radius in (
                (starts[j], segments[j].radius_start),
                (starts[j + 1], segments[j].radius_end),
            ):
                point = offset + (end - offset) * (u - starts[a]) / span
                if not segments[j].contains(point, radius):
                    raise ValueError("explicit tendon route leaves section")
        tendons.append(Tendon(a, b, tuple(offset), tuple(end)))
    design = Design(tuple(segments), tuple(tendons))
    design.validate()
    sensors = []
    for i in range(m.sensor_capacity):
        if e["sensor_active"][i]:
            if (
                config.observation.mode != "pose_sensors"
                or int(e["sensor_segment"][i]) not in slots
            ):
                raise ValueError("sensor requires sensor mode and an active segment")
            sensors.append(
                (
                    i,
                    slots.index(int(e["sensor_segment"][i])),
                    float(e["sensor_fraction"][i]),
                )
            )
        elif e["sensor_segment"][i] != 0 or e["sensor_fraction"][i] != 0:
            raise ValueError("unused sensor fields must be zero")
    key = hashlib.sha256(
        json.dumps({k: v.tolist() for k, v in sorted(e.items())}, sort_keys=True).encode()
    ).hexdigest()
    return Decoded(design, slots, tendon_slots, tuple(sensors), key)


def sample_valid_embodiment(config: Config, rng=None):
    """Sample geometry and optional inserts/joints with routes confined to each soft module."""
    rng = np.random.default_rng(rng)
    e = base_embodiment(config)
    m = config.morphology
    for s in range(m.slots):
        if s % 2 == 0 and rng.random() < 0.4:
            e["segment_kind"][s] = 2
            e["section_aspect_ratio"][s] = 1
            e["segment_length"][s] = rng.uniform(0.25, 1.0) * min(0.04, m.max_rigid_length)
            e["segment_radius_start"][s] = e["segment_radius_end"][s] = np.clip(
                0.012, m.min_radius, m.max_radius
            )
        elif s % 2:
            e["segment_length"][s] *= rng.uniform(0.5, 1)
            e["soft_young_modulus"][s] = np.exp(
                rng.uniform(np.log(m.min_modulus), np.log(m.max_modulus))
            )
    active = np.flatnonzero(e["segment_kind"])
    for s in active:
        e["section_kind"][s] = rng.integers(3)
        if e["section_kind"][s]:
            low = max(
                0.75, m.min_radius / min(e["segment_radius_start"][s], e["segment_radius_end"][s])
            )
            high = min(
                1.25, m.max_radius / max(e["segment_radius_start"][s], e["segment_radius_end"][s])
            )
            e["section_aspect_ratio"][s] = rng.uniform(low, high)
    for s in active[1:]:
        if rng.random() < 0.25:
            e["connection_kind"][s], e["connection_axis"][s] = 1, rng.integers(3)
    for i in np.flatnonzero(e["tendon_active"]):
        segment = min(i // 4, m.soft_modules - 1)
        e["tendon_start_boundary"][i] = int(np.flatnonzero(active == 2 * segment + 1)[0])
        e["tendon_end_boundary"][i] = e["tendon_start_boundary"][i] + 1
    # Vary interface counts as well as geometry; retain at least one ideal tendon.
    active_tendons = np.flatnonzero(e["tendon_active"])
    removed = active_tendons[rng.random(len(active_tendons)) < 0.25]
    if len(removed) == len(active_tendons):
        removed = removed[1:]
    for i in removed:
        for key in (
            "tendon_active",
            "tendon_start_boundary",
            "tendon_end_boundary",
            "tendon_route_start",
            "tendon_route_end",
        ):
            e[key][i] = 0
    if config.observation.mode == "pose_sensors":
        count = int(rng.integers(m.sensor_capacity + 1))
        e["sensor_active"][:] = 0
        e["sensor_segment"][:] = 0
        e["sensor_fraction"][:] = 0
        for i in range(count):
            e["sensor_active"][i] = 1
            e["sensor_segment"][i] = rng.choice(active)
            e["sensor_fraction"][i] = rng.random()
    total = e["segment_length"].sum()
    if total > m.max_length:
        e["segment_length"] *= m.max_length / total * 0.99
    decode(e, config)
    return e
