"""Small serial designs for the first heterogeneous GVS integration."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Segment:
    """A tapered segment; connection describes its proximal joint."""

    length: float
    radius_start: float = 0.01
    radius_end: float = 0.008
    young_modulus: float = 2e6
    rigid: bool = False
    connection: str = "fixed"
    section: str = "circular"
    aspect_ratio: float = 1.0  # material z half extent / material y half extent
    material_damping: float | None = None  # Pa s; None uses the compiler's material default.
    density: float | None = None  # kg/m³; None uses the compiler's material default.
    joint_stiffness: float | None = None  # N m/rad, for the proximal passive joint.
    joint_damping: float | None = None  # N m s/rad, for the proximal passive joint.

    def contains(self, point, radius):
        y, z = point[0] / radius, point[1] / (radius * self.aspect_ratio)
        return max(abs(y), abs(z)) < 1 if self.section == "rectangular" else y * y + z * z < 1

    @property
    def envelope_radius(self):
        factor = (
            math.hypot(1, self.aspect_ratio)
            if self.section == "rectangular"
            else max(1, self.aspect_ratio)
        )
        return max(self.radius_start, self.radius_end) * factor

    @property
    def volume(self):
        area_factor = (4 if self.section == "rectangular" else math.pi) * self.aspect_ratio
        return (
            area_factor
            * self.length
            * (self.radius_start**2 + self.radius_start * self.radius_end + self.radius_end**2)
            / 3
        )


@dataclass(frozen=True)
class Tendon:
    """Constant material-frame offset, spanning [start, end) segment indices.

    These indices also identify the start and end boundaries. A tendon ending
    at a hinge is anchored upstream; a tendon starting there is downstream.
    """

    start: int
    end: int
    offset: tuple[float, float]
    end_offset: tuple[float, float] | None = None


@dataclass(frozen=True)
class Design:
    segments: tuple[Segment, ...]
    tendons: tuple[Tendon, ...]

    def validate(self) -> None:
        if not self.segments or all(s.rigid for s in self.segments):
            raise ValueError("a design needs at least one soft segment")
        if self.segments[0].connection != "fixed":
            raise ValueError("the root mount must be fixed")
        for s in self.segments:
            if s.density is not None and (not math.isfinite(s.density) or s.density <= 0):
                raise ValueError("segment density must be finite and positive")
            for value in (s.joint_stiffness, s.joint_damping):
                if value is not None and (not math.isfinite(value) or value < 0):
                    raise ValueError("joint stiffness and damping must be finite and nonnegative")
                if s.connection == "fixed" and value not in (None, 0):
                    raise ValueError("fixed connections must have zero joint stiffness and damping")
            if s.material_damping is not None and (
                not math.isfinite(s.material_damping) or s.material_damping < 0
            ):
                raise ValueError("material damping must be finite and nonnegative")
            if s.section not in ("circular", "rectangular", "elliptical"):
                raise ValueError("unsupported cross section")
            if not math.isfinite(s.aspect_ratio) or s.aspect_ratio <= 0:
                raise ValueError("section aspect ratio must be finite and positive")
            if s.section == "circular" and s.aspect_ratio != 1:
                raise ValueError("circular section requires aspect ratio one")
            if s.connection not in ("fixed", "revolute_x", "revolute_y", "revolute_z"):
                raise ValueError("unsupported connection")
            if any(
                not math.isfinite(v) or v <= 0
                for v in (s.length, s.radius_start, s.radius_end, s.young_modulus)
            ):
                raise ValueError("segment dimensions and modulus must be finite and positive")
        if not self.tendons:
            raise ValueError("this fixture requires at least one tendon")
        for t in self.tendons:
            if any(isinstance(v, bool) or not isinstance(v, int) for v in (t.start, t.end)):
                raise ValueError("tendon boundaries must be integers")
            if not 0 <= t.start < t.end <= len(self.segments):
                raise ValueError("invalid tendon boundaries")
            if any(s.connection != "fixed" for s in self.segments[t.start + 1 : t.end]):
                raise ValueError("tendons may not cross a revolute connection")
            if len(t.offset) != 2 or not all(math.isfinite(v) for v in t.offset):
                raise ValueError("tendon offset must contain two finite values")
            end = t.offset if t.end_offset is None else t.end_offset
            if len(end) != 2 or not all(math.isfinite(v) for v in end):
                raise ValueError("invalid tendon end offset")
            total = sum(s.length for s in self.segments[t.start : t.end])
            distance = 0.0
            for segment in self.segments[t.start : t.end]:
                for x, radius in (
                    (distance, segment.radius_start),
                    (distance + segment.length, segment.radius_end),
                ):
                    point = tuple(u + (v - u) * x / total for u, v in zip(t.offset, end))
                    if not segment.contains(point, radius):
                        raise ValueError("tendon route must lie inside every traversed section")
                distance += segment.length


def demo_designs() -> tuple[Design, ...]:
    """18-, 36-, and 37-coordinate robots with 2, 3, and 4 tendons."""
    return (
        Design((Segment(0.08),), (Tendon(0, 1, (0.004, 0)), Tendon(0, 1, (-0.004, 0)))),
        Design(
            (Segment(0.06), Segment(0.05, young_modulus=1e6)),
            (
                Tendon(0, 2, (0.004, 0)),
                Tendon(0, 2, (-0.004, 0)),
                Tendon(1, 2, (0, 0.004)),
            ),
        ),
        Design(
            (
                Segment(0.05),
                Segment(0.02, rigid=True),
                Segment(0.04, connection="revolute_y"),
            ),
            (
                Tendon(0, 2, (0.004, 0)),
                Tendon(0, 2, (-0.004, 0)),
                Tendon(2, 3, (0, 0.004)),
                Tendon(2, 3, (0, -0.004)),
            ),
        ),
    )
