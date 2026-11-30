"""Fixed-shape design schema with coupled routing and connection validation."""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np
from gymnasium import spaces

from .config import Config
from .morphology import Design, Segment, Tendon

SEGMENT_FIELDS = (
    "segment_kind",
    "section_kind",
    "section_aspect_ratio",
    "connection_kind",
    "connection_axis",
    "joint_stiffness",
    "joint_damping",
    "segment_length",
    "segment_density",
    "segment_radius_start",
    "segment_radius_end",
    "soft_young_modulus",
    "soft_material_damping",
)
TENDON_FIELDS = (
    "tendon_active",
    "tendon_start_boundary",
    "tendon_end_boundary",
    "tendon_route_start",
    "tendon_route_end",
)


def upper_bound(value):
    return np.inf if value is None else value


@dataclass(frozen=True)
class Decoded:
    design: Design
    slots: tuple[int, ...]
    tendon_slots: tuple[int, ...]
    sensors: tuple[tuple[int, int, float], ...]  # sensor slot, active segment, fraction
    key: str


def embodiment_space(config: Config):
    m = config.morphology
    s, t, k = m.max_segments, m.tendon_capacity, m.sensor_capacity

    def ints(high, shape):
        return spaces.Box(0, high, shape, np.int32)

    def floats(high, shape, low=0):
        return spaces.Box(low, high, shape, np.float64)

    return spaces.Dict(
        {
            "segment_kind": ints(2, (s,)),
            "section_kind": ints(2, (s,)),  # circular, rectangular, elliptical
            "section_aspect_ratio": floats(upper_bound(m.max_aspect_ratio), (s,)),
            "connection_kind": ints(1, (s,)),
            "connection_axis": ints(2, (s,)),
            "joint_stiffness": floats(np.inf, (s,)),
            "joint_damping": floats(np.inf, (s,)),
            "segment_density": floats(np.inf, (s,)),
            "segment_length": floats(
                max(upper_bound(m.max_soft_length), upper_bound(m.max_rigid_length)), (s,)
            ),
            "segment_radius_start": floats(upper_bound(m.max_radius), (s,)),
            "segment_radius_end": floats(upper_bound(m.max_radius), (s,)),
            "soft_young_modulus": floats(m.max_modulus, (s,)),
            "soft_material_damping": floats(np.inf, (s,)),
            "tendon_active": ints(1, (t,)),
            "tendon_start_boundary": ints(s, (t,)),
            "tendon_end_boundary": ints(s, (t,)),
            "tendon_route_start": floats(
                upper_bound(m.max_radius), (t, 2), -upper_bound(m.max_radius)
            ),
            "tendon_route_end": floats(
                upper_bound(m.max_radius), (t, 2), -upper_bound(m.max_radius)
            ),
            "sensor_active": ints(1, (k,)),
            "sensor_segment": ints(s - 1, (k,)),
            "sensor_fraction": floats(1, (k,)),
        }
    )


def base_embodiment(config: Config, *, num_segments: int | None = None):
    """Build a compact all-soft starting design, independent of the segment capacity."""
    space = embodiment_space(config)
    e = {key: np.zeros(leaf.shape, dtype=leaf.dtype) for key, leaf in space.spaces.items()}
    m = config.morphology
    count = min(3, m.max_segments) if num_segments is None else num_segments
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= m.max_segments:
        raise ValueError("base segment count must be an integer within max_segments")
    aspect = np.clip(1.0, m.min_aspect_ratio, upper_bound(m.max_aspect_ratio))
    radius_low = m.min_radius / min(1.0, aspect)
    radius_high = upper_bound(m.max_radius) / max(1.0, aspect)
    if radius_low > radius_high:
        raise ValueError("section bounds cannot accommodate the base design")
    for s in range(count):
        e["segment_kind"][s] = 1
        e["segment_density"][s] = m.density
        e["section_kind"][s] = 0 if aspect == 1 else 2
        e["section_aspect_ratio"][s] = aspect
        e["segment_length"][s] = min(
            max(0.10, m.min_tendon_reference_length),
            upper_bound(m.max_length) / count,
            upper_bound(m.max_soft_length),
        )
        e["segment_radius_start"][s] = np.clip(0.012, radius_low, radius_high)
        e["segment_radius_end"][s] = np.clip(0.010, radius_low, radius_high)
        e["soft_young_modulus"][s] = np.clip(1e6, m.min_modulus, m.max_modulus)
        e["soft_material_damping"][s] = m.material_damping
    n = min(m.tendon_capacity, 4 * count)
    for i in range(n):
        segment = min(i // 4, count - 1)
        angle = (i % 4) * np.pi / 2
        offset = (
            0.6
            * e["segment_radius_end"][segment]
            * min(1.0, aspect)
            * np.array([np.cos(angle), np.sin(angle)])
        )
        e["tendon_active"][i] = 1
        # A configured short segment is valid when its tendon spans other segments.
        if e["segment_length"][segment] < m.min_tendon_reference_length:
            e["tendon_start_boundary"][i] = 0
            e["tendon_end_boundary"][i] = count
        else:
            e["tendon_start_boundary"][i] = segment
            e["tendon_end_boundary"][i] = segment + 1
        e["tendon_route_start"][i] = e["tendon_route_end"][i] = offset
    if config.observation.mode == "pose_sensors":
        for i in range(min(m.sensor_capacity, count)):
            e["sensor_active"][i] = 1
            e["sensor_segment"][i] = i
            e["sensor_fraction"][i] = 0.9
    decode(e, config)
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
    if not (kinds == 1).any():
        raise ValueError("a design needs at least one soft segment")
    slots = tuple(map(int, np.flatnonzero(kinds)))
    segments = []
    for slot in range(m.max_segments):
        kind = kinds[slot]
        if kind == 0:
            if any(e[key][slot] != 0 for key in SEGMENT_FIELDS):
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
        if not 0 < length <= upper_bound(m.max_soft_length if kind == 1 else m.max_rigid_length):
            raise ValueError("invalid active segment length")
        if min(r0, r1) <= 0 or min(r0, r1) < m.min_radius:
            raise ValueError("active radius below physical bound")
        if (
            kind == 1
            and not m.min_modulus <= modulus <= m.max_modulus
            or kind == 2
            and modulus != 0
        ):
            raise ValueError("invalid modulus for segment kind")
        damping = float(e["soft_material_damping"][slot])
        density = float(e["segment_density"][slot])
        if density <= 0:
            raise ValueError("active segment density must be positive")
        if kind == 2 and damping != 0:
            raise ValueError("rigid segment material damping must be zero")
        section = ("circular", "rectangular", "elliptical")[int(e["section_kind"][slot])]
        aspect = float(e["section_aspect_ratio"][slot])
        if aspect <= 0 or aspect < m.min_aspect_ratio or (section == "circular" and aspect != 1):
            raise ValueError("invalid section aspect ratio")
        secondary = np.asarray([r0, r1]) * aspect
        if (
            not np.isfinite(secondary).all()
            or (secondary <= 0).any()
            or (secondary < m.min_radius).any()
            or (secondary > upper_bound(m.max_radius)).any()
        ):
            raise ValueError("secondary section dimension outside physical bounds")
        connection = int(e["connection_kind"][slot])
        axis = int(e["connection_axis"][slot])
        joint_stiffness = float(e["joint_stiffness"][slot])
        joint_damping = float(e["joint_damping"][slot])
        if (not segments and connection) or (not connection and axis):
            raise ValueError("root/fixed connection must use canonical fixed fields")
        if not connection and (joint_stiffness != 0 or joint_damping != 0):
            raise ValueError("fixed connections must have zero joint stiffness and damping")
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
                damping,
                density,
                joint_stiffness,
                joint_damping,
            )
        )
    total = sum(s.length for s in segments)
    if not np.isfinite(total):
        raise ValueError("nonfinite total backbone length")
    if total > upper_bound(m.max_length):
        raise ValueError("backbone exceeds maximum length")
    tendon_slots = tuple(map(int, np.flatnonzero(e["tendon_active"])))
    tendons = []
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
        span = sum(s.length for s in segments[a:b])
        path_length = np.hypot(span, np.hypot(*(end - offset)))
        if not np.isfinite(path_length):
            raise ValueError("nonfinite tendon path length")
        if path_length < m.min_tendon_reference_length and not math.isclose(
            path_length, m.min_tendon_reference_length, rel_tol=1e-12, abs_tol=0
        ):
            raise ValueError("tendon path below configured minimum")
        distance = 0.0
        for j in range(a, b):
            for u, radius in (
                (distance, segments[j].radius_start),
                (distance + segments[j].length, segments[j].radius_end),
            ):
                point = offset + (end - offset) * (u / span)
                if not segments[j].contains(point, radius):
                    raise ValueError("explicit tendon route leaves section")
            distance += segments[j].length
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
    """Sample a finite proposal range within the configured acceptance bounds.

    Typical lengths are 5–10 cm soft and 1–4 cm rigid; these proposal ranges
    are not validity limits. Tendons stay within individual soft segments.
    """
    rng = np.random.default_rng(rng)
    e = base_embodiment(config)
    m = config.morphology
    template = {key: e[key][0] for key in SEGMENT_FIELDS}
    for key in SEGMENT_FIELDS:
        e[key][:] = 0
    count = int(rng.integers(1, m.max_segments + 1))
    active = np.sort(rng.choice(m.max_segments, count, replace=False))
    kinds = rng.choice([1, 2], count, p=[0.7, 0.3])
    if not (kinds == 1).any():
        kinds[rng.integers(count)] = 1
    for slot, kind in zip(active, kinds):
        for key, value in template.items():
            e[key][slot] = value
        e["segment_kind"][slot] = kind
        e["segment_density"][slot] = m.density * np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        if kind == 1:
            low = max(min(0.05, upper_bound(m.max_soft_length)), m.min_tendon_reference_length)
            high = min(max(0.10, low), upper_bound(m.max_soft_length))
            if high < low:
                raise ValueError(
                    "sampler's within-segment tendons cannot meet the minimum path length"
                )
            e["segment_length"][slot] = rng.uniform(low, high)
            e["soft_young_modulus"][slot] = np.exp(
                rng.uniform(np.log(m.min_modulus), np.log(m.max_modulus))
            )
            e["soft_material_damping"][slot] = rng.uniform(0, max(2000.0, 2 * m.material_damping))
        else:
            e["soft_young_modulus"][slot] = e["soft_material_damping"][slot] = 0
            high = min(0.04, upper_bound(m.max_rigid_length))
            e["segment_length"][slot] = rng.uniform(0.25 * high, high)
    soft_slots = active[kinds == 1]
    for slot in active:
        low = max(
            0.75,
            m.min_aspect_ratio,
            m.min_radius / min(e["segment_radius_start"][slot], e["segment_radius_end"][slot]),
        )
        high = min(
            1.25,
            upper_bound(m.max_aspect_ratio),
            upper_bound(m.max_radius)
            / max(e["segment_radius_start"][slot], e["segment_radius_end"][slot]),
        )
        if low <= high:
            e["section_kind"][slot] = rng.integers(3) if low <= 1 <= high else rng.integers(1, 3)
            e["section_aspect_ratio"][slot] = (
                1 if e["section_kind"][slot] == 0 else rng.uniform(low, high)
            )
    for slot in active[1:]:
        if rng.random() < 0.25:
            e["connection_kind"][slot], e["connection_axis"][slot] = 1, rng.integers(3)
            e["joint_stiffness"][slot] = rng.uniform(0, 2 * m.joint_stiffness)
            e["joint_damping"][slot] = rng.uniform(0, 2 * m.joint_damping)
    if m.max_length is not None and e["segment_length"].sum() > m.max_length:
        # Preserve the minimum path length of local soft-segment tendons.
        floors = np.zeros(m.max_segments)
        floors[soft_slots] = m.min_tendon_reference_length
        available = m.max_length - floors.sum()
        if available <= 0:
            raise ValueError("sampler cannot fit its local tendons within the total length bound")
        excess = e["segment_length"] - floors
        e["segment_length"] = floors + excess * (available / excess.sum())
    for key in TENDON_FIELDS:
        e[key][:] = 0
    for i in range(int(rng.integers(1, m.tendon_capacity + 1))):
        slot = int(rng.choice(soft_slots))
        segment = int(np.flatnonzero(active == slot)[0])
        angle = rng.uniform(0, 2 * np.pi)
        radius = 0.6 * min(e["segment_radius_start"][slot], e["segment_radius_end"][slot])
        offset = radius * np.array([np.cos(angle), np.sin(angle) * e["section_aspect_ratio"][slot]])
        e["tendon_active"][i] = 1
        e["tendon_start_boundary"][i] = segment
        e["tendon_end_boundary"][i] = segment + 1
        e["tendon_route_start"][i] = e["tendon_route_end"][i] = offset
    for key in ("sensor_active", "sensor_segment", "sensor_fraction"):
        e[key][:] = 0
    if config.observation.mode == "pose_sensors":
        for i in range(int(rng.integers(m.sensor_capacity + 1))):
            e["sensor_active"][i] = 1
            e["sensor_segment"][i] = rng.choice(active)
            e["sensor_fraction"][i] = rng.random()
    decode(e, config)
    return e
