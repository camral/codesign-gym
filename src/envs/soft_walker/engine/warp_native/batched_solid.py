"""Batched multi-environment forward Lagrangian solver (Spring2D, Beam3D, HexFEM3D).

Direct multi-environment mirror of ``solid_kernels.py``, ``solid_tangents.py``,
``solid_step.py``, and ``solid_episode.py`` operating over a leading batch
dimension ``B`` inside a single CUDA graph.

Design choices:
- Forward-only (no reverse-mode episode tape or checkpoint storage).
- Exact same backward-Euler equations, tolerances, contact laws, and status
  codes as the scalar reference, with per-lane active masking so converged or
  unselected lanes are untouched.
- Persistent ``settling`` and ``step`` CUDA graphs reused across heterogeneous
  ``reset()`` calls via in-place per-lane model array updates.
- All three drivers (Spring2D, Beam3D, HexFEM3D) use analytic element and
  contact tangents with ``enable_backward=False`` everywhere (zero Warp AD
  kernels). HexFEM3D uses a matrix-free QP matvec + 3x3 nodal block-diagonal
  preconditioner; Beam3D uses a 6x6 nodal block-diagonal preconditioner.
"""

from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Sequence

import numpy as np
import warp as wp

from ...contracts.metrics import (
    COUNT_BACKTRACKS,
    COUNT_LINEAR_SOLVES,
    COUNT_NEWTON_ITERATIONS,
    LEDGER_DISSIPATED,
    LEDGER_TIME,
    LEDGER_WIDTH,
    LEDGER_WORK_POSITIVE,
    LEDGER_WORK_SIGNED,
    NEWTON_COUNT_WIDTH,
    WORK_INCREMENT_WIDTH,
)
from ...contracts.status_codes import ROOT_OK
from ..physics.physics_constants import (
    BEAM_MAX_RELATIVE_ROTATION,
    BEAM_MAX_STEP_ROTATION,
    BEAM_MIN_LENGTH_RATIO,
    SO3_SERIES_SQUARED_THRESHOLD,
    SPRING_SQUARED_LENGTH_FLOOR,
)
from ._terrain import populate_terrain
from .batched_gmres import BatchedAdaptiveGMRES
from .batched_iteration import batched_iteration_kernels
from .kernels import kernels as mpm_kernels
from .local import functions
from .solid_model import SolidBundle, SolidConfig, terrain_struct
from .work import positive_work_function

from .host_types import FieldArrays, HostArray


# Per-lane model fields whose values can vary across heterogeneous embodiments.
_BATCHED_MODEL_FIELDS = (
    "reference",
    "mass",
    "inertia",
    "free",
    "cell_alpha",
    "stiffness",
    "damping",
    "length",
    "routing",
    "extension",
    "bending",
    "axis",
    "young",
    "poisson",
    "strength",
    "direction",
    "kind",
    "channel",
    "alpha",
    "weights",
    "contact_area",
)

# Shared topology/quadrature fields identical across all lanes of a preset.
_SHARED_MODEL_FIELDS = ("entities", "cells", "gradients", "offsets")

_INT_FIELDS = frozenset(("entities", "cells", "kind", "channel"))
_VEC_FIELDS = frozenset(("reference", "free", "axis", "direction", "gradients", "offsets"))
_MAT_FIELDS = frozenset(("extension", "bending"))


@lru_cache(maxsize=6)
def batched_solid_kernels(physics: "str", precision: "str") -> "SimpleNamespace":
    """Return cached batched spring/beam/FEM kernels with leading batch dimension B."""
    if physics not in ("spring", "beam", "fem"):
        raise ValueError("Unknown Lagrangian model")
    D = 2 if physics == "spring" else 3
    Q = 6 if physics == "beam" else D
    N = 8 if physics == "fem" else 2
    L = N * Q
    local, base = functions(D, precision), mpm_kernels(D, precision)
    positive_work = positive_work_function(precision)
    real, vec, mat = local.scalar, local.vector, local.matrix
    spring_length_floor = wp.constant(real(SPRING_SQUARED_LENGTH_FLOOR))
    so3_series_squared_threshold = wp.constant(real(SO3_SERIES_SQUARED_THRESHOLD))
    beam_min_length_ratio = wp.constant(real(BEAM_MIN_LENGTH_RATIO))
    beam_max_relative_rotation = wp.constant(real(BEAM_MAX_RELATIVE_ROTATION))
    beam_max_step_rotation_squared = wp.constant(real(BEAM_MAX_STEP_ROTATION**2))
    qvec = wp.types.vector(length=Q, dtype=real)
    qmat = wp.types.matrix(shape=(Q, Q), dtype=real)
    lvec = wp.types.vector(length=L, dtype=real)
    Terrain, Parameters = base.Model, base.Parameters
    eye = wp.constant(mat(*[float(i == j) for i in range(D) for j in range(D)]))
    module = f"envs.soft_walker.engine.warp_native.batched_solid_{physics}_{precision}_v2"

    def struct(cls: "type") -> "wp.codegen.Struct":
        return wp.struct(cls, module=module)

    @struct
    class BatchedModel:
        reference: wp.array2d(dtype=vec)
        mass: wp.array2d(dtype=real)
        inertia: wp.array2d(dtype=real)
        free: wp.array2d(dtype=vec)
        entities: wp.array2d(dtype=int)
        cells: wp.array2d(dtype=int)
        cell_alpha: wp.array2d(dtype=real)
        stiffness: wp.array2d(dtype=real)
        damping: wp.array2d(dtype=real)
        length: wp.array2d(dtype=real)
        routing: wp.array3d(dtype=real)
        extension: wp.array2d(dtype=mat)
        bending: wp.array2d(dtype=mat)
        axis: wp.array2d(dtype=vec)
        young: wp.array2d(dtype=real)
        poisson: wp.array2d(dtype=real)
        strength: wp.array2d(dtype=real)
        direction: wp.array2d(dtype=vec)
        kind: wp.array2d(dtype=int)
        channel: wp.array2d(dtype=int)
        alpha: wp.array2d(dtype=real)
        gradients: wp.array2d(dtype=vec)
        weights: wp.array3d(dtype=real)
        contact_area: wp.array3d(dtype=real)
        offsets: wp.array(dtype=vec)
        terrain: Terrain
        h: real
        area_ref: real
        min_length_ratio: real
        min_area_ratio: real
        legacy_contact: int

    @struct
    class BatchedState:
        u: wp.array2d(dtype=vec)
        v: wp.array2d(dtype=vec)
        rotation: wp.array2d(dtype=mat)
        omega: wp.array2d(dtype=vec)
        actuator: wp.array2d(dtype=real)
        ledger: wp.array2d(dtype=real)
        status: wp.array(dtype=int)

    @wp.func(module=module)
    def skew(v: vec):
        out = mat()
        if wp.static(D == 3):
            out = mat(real(0), -v[2], v[1], v[2], real(0), -v[0], -v[1], v[0], real(0))
        return out

    @wp.func(module=module)
    def exp_so3(v: vec):
        t2 = wp.dot(v, v)
        a, b = real(0), real(0)
        if t2 < so3_series_squared_threshold:
            a = real(1) - t2 / real(6) + t2 * t2 / real(120)
            b = real(0.5) - t2 / real(24) + t2 * t2 / real(720)
        else:
            t = wp.sqrt(t2)
            a, b = wp.sin(t) / t, (real(1) - wp.cos(t)) / t2
        K = skew(v)
        return eye + a * K + b * K * K

    @wp.func(module=module)
    def log_so3(R: mat):
        v = vec()
        if wp.static(D == 3):
            v = real(0.5) * vec(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1])
        s2 = wp.dot(v, v)
        factor = real(0)
        if s2 < so3_series_squared_threshold:
            factor = real(1) + s2 / real(6) + real(3) * s2 * s2 / real(40)
        else:
            s = wp.sqrt(s2)
            factor = wp.atan2(s, (wp.trace(R) - real(1)) / real(2)) / s
        return factor * v

    @wp.func(module=module)
    def left_jacobian(v: vec):
        t2 = wp.dot(v, v)
        b, c = real(0), real(0)
        if t2 < so3_series_squared_threshold:
            b = real(0.5) - t2 / real(24) + t2 * t2 / real(720)
            c = real(1.0 / 6.0) - t2 / real(120) + t2 * t2 / real(5040)
        else:
            t = wp.sqrt(t2)
            b = (real(1) - wp.cos(t)) / t2
            c = (t - wp.sin(t)) / (t2 * t)
        K = skew(v)
        return eye + b * K + c * K * K

    @wp.func(module=module)
    def left_inverse(v: vec):
        t2 = wp.dot(v, v)
        c = real(0)
        if t2 < so3_series_squared_threshold:
            c = real(1.0 / 12.0) + t2 / real(720) + t2 * t2 / real(30240)
        else:
            t = wp.sqrt(t2)
            c = (real(1) - real(0.5) * t / wp.tan(real(0.5) * t)) / t2
        K = skew(v)
        return eye - real(0.5) * K + c * K * K

    @wp.func(module=module)
    def d_left_jacobian(v: vec, dv: vec):
        t2 = wp.dot(v, v)
        dt2 = real(2) * wp.dot(v, dv)
        b, db, c, dc = real(0), real(0), real(0), real(0)
        if t2 < so3_series_squared_threshold:
            b = real(0.5) - t2 / real(24) + t2 * t2 / real(720)
            db = -real(1.0 / 24.0) + t2 / real(360)
            c = real(1.0 / 6.0) - t2 / real(120) + t2 * t2 / real(5040)
            dc = -real(1.0 / 120.0) + t2 / real(2520)
        else:
            t = wp.sqrt(t2)
            st = wp.sin(t)
            ct = wp.cos(t)
            omc = real(1) - ct
            b = omc / t2
            db = (t * st - real(2) * omc) / (real(2) * t2 * t2)
            c = (t - st) / (t2 * t)
            dc = (t * omc - real(3) * (t - st)) / (real(2) * t2 * t2 * t)
        K = skew(v)
        dK = skew(dv)
        return (db * dt2) * K + b * dK + (dc * dt2) * (K * K) + c * (dK * K + K * dK)

    @wp.func(module=module)
    def d_left_inverse(v: vec, dv: vec):
        t2 = wp.dot(v, v)
        dt2 = real(2) * wp.dot(v, dv)
        c, dc = real(0), real(0)
        if t2 < so3_series_squared_threshold:
            c = real(1.0 / 12.0) + t2 / real(720) + t2 * t2 / real(30240)
            dc = real(1.0 / 720.0) + t2 / real(15120)
        else:
            t = wp.sqrt(t2)
            u = real(0.5) * t
            cot_u = real(1) / wp.tan(u)
            c = (real(1) - u * cot_u) / t2
            dc = (
                real(0.25) * t * (u * (real(1) + cot_u * cot_u) - cot_u) - (real(1) - u * cot_u)
            ) / (t2 * t2)
        K = skew(v)
        dK = skew(dv)
        return -real(0.5) * dK + (dc * dt2) * (K * K) + c * (dK * K + K * dK)

    @wp.func(module=module)
    def part(z: lvec, a: int):
        out = qvec()
        for d in range(Q):
            out[d] = z[a * Q + d]
        return out

    @wp.func(module=module)
    def node_value(b: int, z: qvec, node: int, m: BatchedModel, s: BatchedState, p: Parameters):
        v, w = vec(), vec()
        for d in range(D):
            v[d] = p.velocity_ref * z[d] * m.free[b, node][d]
            if wp.static(physics == "beam"):
                w[d] = p.velocity_ref * z[d + 3] / m.h
        u = s.u[b, node] + vec()
        R = s.rotation[b, node] + mat()
        if m.mass[b, node] > real(0):
            u = u + p.dt * v
            if wp.static(physics == "beam"):
                R = exp_so3(p.dt * w) * R
        else:
            u, v, w, R = vec(), vec(), vec(), eye
        return u, v, R, w

    @wp.func(module=module)
    def amount(b: int, e: int, a: wp.array2d(dtype=real), m: BatchedModel):
        out = real(0)
        for c in range(a.shape[1]):
            out = out + m.routing[b, e, c] * a[b, c]
        return out

    @wp.func(module=module)
    def amount_change(
        b: int, e: int, old: wp.array2d(dtype=real), new: wp.array2d(dtype=real), m: BatchedModel
    ):
        value = real(0)
        for c in range(new.shape[1]):
            value = value + m.routing[b, e, c] * (new[b, c] - old[b, c])
        return value

    @wp.func(module=module)
    def beam_data(
        b: int,
        e: int,
        ui: vec,
        uj: vec,
        Ri: mat,
        Rj: mat,
        a: wp.array2d(dtype=real),
        m: BatchedModel,
        p: Parameters,
    ):
        r = log_so3(wp.transpose(Ri) * Rj)
        mid = Ri * exp_so3(real(0.5) * r)
        local_delta = wp.transpose(mid - eye) * m.axis[b, e] + wp.transpose(mid) * (uj - ui) / m.h
        gamma = local_delta - local.expm1(p.log_stretch * amount(b, e, a, m)) * m.axis[b, e]
        return r, mid, gamma

    @wp.func(module=module)
    def interaction_force(
        b: int,
        e: int,
        z: lvec,
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        a: wp.array2d(dtype=real),
    ):
        result = lvec()
        if wp.static(physics == "spring"):
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            delta = m.reference[b, j] - m.reference[b, i] + uj - ui
            length = wp.sqrt(wp.dot(delta, delta) + spring_length_floor)
            n = delta / length
            preferred = m.length[b, e] * wp.exp(amount(b, e, a, m))
            speed = wp.dot(vj - vi, n)
            f = (m.stiffness[b, e] * (length - preferred) + m.damping[b, e] * speed) * n
            for d in range(D):
                result[d] = f[d]
                result[Q + d] = -f[d]
        elif wp.static(physics == "beam"):
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            r, mid, gamma = beam_data(b, e, ui, uj, Ri, Rj, a, m, p)
            f = mid * m.extension[b, e] * gamma
            delta = m.h * m.axis[b, e] + uj - ui
            inv = left_inverse(r)
            H = real(0.5) * Ri * left_jacobian(real(0.5) * r) * inv * wp.transpose(Ri)
            bend_moment = Ri * wp.transpose(inv) * m.bending[b, e] * r / m.h
            moment = wp.cross(delta, f)
            ti = wp.transpose(eye - H) * moment + bend_moment
            tj = wp.transpose(H) * moment - bend_moment
            for d in range(3):
                result[d] = f[d]
                result[d + 3] = ti[d]
                result[d + 6] = -f[d]
                result[d + 9] = tj[d]
        else:
            if m.alpha[b, e] > real(0):
                strain = p.log_stretch * m.strength[b, e] * a[b, m.channel[b, e]]
                for qp in range(8):
                    delta = mat()
                    for nb in range(8):
                        u, v, R, w = node_value(b, part(z, nb), m.entities[e, nb], m, s, p)
                        delta = delta + wp.outer(u, m.gradients[qp, nb])
                    stress = local.stress(
                        delta,
                        m.young[b, e],
                        m.poisson[b, e],
                        strain,
                        m.direction[b, e],
                        m.kind[b, e],
                    )
                    for nb in range(8):
                        f = -m.alpha[b, e] * m.weights[b, e, qp] * stress * m.gradients[qp, nb]
                        increment = lvec()
                        for d in range(3):
                            increment[nb * 3 + d] = f[d]
                        result = result + increment
        return result

    @wp.func(module=module)
    def contact_value(b: int, node: int, z: qvec, m: BatchedModel, s: BatchedState, p: Parameters):
        u, v, R, omega = node_value(b, z, node, m, s, p)
        force, torque = vec(), vec()
        energy, dissipation = real(0), real(0)
        if p.contact != 0 and m.mass[b, node] > real(0):
            for face in range(m.contact_area.shape[2]):
                r, velocity = vec(), v
                if wp.static(physics == "beam"):
                    r = R * m.offsets[face]
                    velocity = v + wp.cross(omega, r)
                x = m.reference[b, node] + u + r
                area = m.contact_area[b, node, face]
                cf, ce, cd = vec(), real(0), real(0)
                if wp.static(physics == "spring"):
                    if m.legacy_contact != 0:
                        depth = p.width * local.softplus((m.terrain.plane_offset - x[1]) / p.width)
                        gate = local.sigmoid((m.terrain.plane_offset - x[1]) / p.width)
                        normal = area * depth * gate
                        cf = vec(
                            -p.friction * normal * wp.tanh(velocity[0] / p.velocity_width), normal
                        )
                        ce, cd = real(0.5) * area * depth * depth, -cf[0] * velocity[0]
                    else:
                        cf, cd = base.contact(x, velocity, area, m.terrain, p)
                else:
                    cf, cd = base.contact(x, velocity, area, m.terrain, p)
                force = force + cf
                if wp.static(physics == "beam"):
                    torque = torque + wp.cross(r, cf)
                energy, dissipation = energy + ce, dissipation + cd
        gravity = vec()
        gravity[p.axis] = -m.mass[b, node] * p.gravity
        force = force + gravity
        result = qvec()
        for d in range(D):
            result[d] = force[d]
            if wp.static(physics == "beam"):
                result[d + 3] = torque[d]
        return result, energy, dissipation

    @wp.func(module=module)
    def gather(b: int, e: int, q: wp.array2d(dtype=qvec), m: BatchedModel):
        out = lvec()
        for a in range(N):
            value = q[b, m.entities[e, a]]
            for d in range(Q):
                out[a * Q + d] = value[d]
        return out

    @wp.func(module=module)
    def row_scale(b: int, node: int, d: int, m: BatchedModel, p: Parameters):
        out = real(0)
        if m.mass[b, node] > real(0):
            if d < D:
                out = p.dt * m.free[b, node][d] / (m.mass[b, node] * p.velocity_ref)
            elif wp.static(physics == "beam"):
                out = p.dt * m.h / (m.inertia[b, node] * p.velocity_ref)
        return out

    # --- Forward kernels (ALL enable_backward=False) ---

    @wp.kernel(module=module, enable_backward=False)
    def actuator(
        s: BatchedState,
        command: wp.array2d(dtype=real),
        p: Parameters,
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=real),
    ):
        b, c = wp.tid()
        if active[b] == 0:
            return
        out[b, c] = command[b, c] + (s.actuator[b, c] - command[b, c]) * wp.exp(-p.dt / p.tau)

    @wp.kernel(module=module, enable_backward=False)
    def zero_qvec(active: wp.array(dtype=int), out: wp.array2d(dtype=qvec)):
        b, i = wp.tid()
        if active[b] == 0:
            return
        out[b, i] = qvec()

    @wp.kernel(module=module, enable_backward=False)
    def force_kernel(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        a: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, e = wp.tid()
        if active[b] == 0:
            return
        f = interaction_force(b, e, gather(b, e, q, m), m, s, p, a)
        for nb in range(N):
            wp.atomic_add(out, b, m.entities[e, nb], part(f, nb))

    fem_force_qp = None
    if physics == "fem":
        @wp.kernel(module=module, enable_backward=False)
        def fem_force_qp(
            m: BatchedModel,
            s: BatchedState,
            p: Parameters,
            q: wp.array2d(dtype=qvec),
            a: wp.array2d(dtype=real),
            active: wp.array(dtype=int),
            out: wp.array2d(dtype=qvec),
        ):
            b, e, qp = wp.tid()
            if active[b] == 0 or m.alpha[b, e] <= real(0):
                return
            delta = mat()
            for nb in range(8):
                node = m.entities[e, nb]
                u, v, R, w = node_value(b, q[b, node], node, m, s, p)
                delta = delta + wp.outer(u, m.gradients[qp, nb])
            strain = p.log_stretch * m.strength[b, e] * a[b, m.channel[b, e]]
            stress = local.stress(
                delta,
                m.young[b, e],
                m.poisson[b, e],
                strain,
                m.direction[b, e],
                m.kind[b, e],
            )
            scale = -m.alpha[b, e] * m.weights[b, e, qp]
            for nb in range(8):
                f = scale * (stress * m.gradients[qp, nb])
                wp.atomic_add(out, b, m.entities[e, nb], f)

    @wp.kernel(module=module, enable_backward=False)
    def node_residual(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        elastic: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        cf, energy, dissipation = contact_value(b, i, q[b, i], m, s, p)
        f = elastic[b, i] + cf
        elastic[b, i] = qvec()
        result = qvec()
        for d in range(Q):
            previous = real(0)
            if m.mass[b, i] > real(0):
                if d < D:
                    previous = s.v[b, i][d] * m.free[b, i][d] / p.velocity_ref
                elif wp.static(physics == "beam"):
                    previous = m.h * s.omega[b, i][d - 3] / p.velocity_ref
            result[d] = q[b, i][d] - previous - row_scale(b, i, d, m, p) * f[d]
        out[b, i] = result

    @wp.kernel(module=module, enable_backward=False)
    def prepare_guess(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        value = qvec()
        if m.mass[b, i] > real(0):
            for d in range(D):
                value[d] = s.v[b, i][d] * m.free[b, i][d] / p.velocity_ref
                if wp.static(physics == "beam"):
                    value[d + 3] = m.h * s.omega[b, i][d] / p.velocity_ref
        out[b, i] = value

    # --- Analytic element tangent for Spring2D and HexFEM3D (enable_backward=False) ---

    @wp.kernel(module=module, enable_backward=False)
    def analytic_build_blocks(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        a: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        rows: wp.array3d(dtype=lvec),
    ):
        b, e, row = wp.tid()
        if active[b] == 0:
            return
        z = gather(b, e, q, m)
        result = lvec()
        if wp.static(physics == "spring"):
            i, j = m.entities[e, 0], m.entities[e, 1]
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            delta = m.reference[b, j] - m.reference[b, i] + uj - ui
            length = wp.sqrt(wp.dot(delta, delta) + spring_length_floor)
            normal = delta / length
            relative = vj - vi
            speed = wp.dot(relative, normal)
            preferred = m.length[b, e] * wp.exp(amount(b, e, a, m))
            tension = m.stiffness[b, e] * (length - preferred) + m.damping[b, e] * speed
            nn = wp.outer(normal, normal)
            normal_derivative = (eye - nn) / length
            position_derivative = (
                m.stiffness[b, e] * nn
                + m.damping[b, e] * wp.outer(normal, normal_derivative * relative)
                + tension * normal_derivative
            )
            derivative = p.velocity_ref * (p.dt * position_derivative + m.damping[b, e] * nn)
            sign_row = real(1)
            if row >= Q:
                sign_row = real(-1)
            for column in range(L):
                node = m.entities[e, column // Q]
                sign_column = real(-1)
                if column >= Q:
                    sign_column = real(1)
                if m.mass[b, node] > real(0):
                    result[column] = (
                        sign_row
                        * sign_column
                        * derivative[row % Q, column % Q]
                        * m.free[b, node][column % Q]
                    )
        elif wp.static(physics == "fem"):
            if m.alpha[b, e] > real(0):
                row_node, row_axis = row // D, row % D
                unit = vec()
                unit[row_axis] = real(1)
                strain = p.log_stretch * m.strength[b, e] * a[b, m.channel[b, e]]
                for qp in range(8):
                    delta = mat()
                    for nb in range(8):
                        u, v, R, w = node_value(b, part(z, nb), m.entities[e, nb], m, s, p)
                        delta = delta + wp.outer(u, m.gradients[qp, nb])
                    increment = wp.outer(unit, m.gradients[qp, row_node])
                    stress_increment = local.tangent(
                        delta,
                        increment,
                        m.young[b, e],
                        m.poisson[b, e],
                        strain,
                        m.direction[b, e],
                        m.kind[b, e],
                    )
                    contribution = lvec()
                    for nb in range(8):
                        node = m.entities[e, nb]
                        if m.mass[b, node] > real(0):
                            value = (
                                -m.alpha[b, e]
                                * m.weights[b, e, qp]
                                * p.dt
                                * p.velocity_ref
                                * (stress_increment * m.gradients[qp, nb])
                            )
                            for axis in range(D):
                                contribution[nb * D + axis] = value[axis] * m.free[b, node][axis]
                    result = result + contribution
        rows[b, e, row] = result

    @wp.kernel(module=module, enable_backward=False)
    def zero_qmat(active: wp.array(dtype=int), out: wp.array2d(dtype=qmat)):
        b, i = wp.tid()
        if active[b] == 0:
            return
        out[b, i] = qmat()

    fem_cache_qp = None
    fem_apply_qp = None
    fem_invert_blocks = None
    if physics == "fem":
        @wp.kernel(module=module, enable_backward=False)
        def fem_cache_qp(
            m: BatchedModel,
            s: BatchedState,
            p: Parameters,
            q: wp.array2d(dtype=qvec),
            a: wp.array2d(dtype=real),
            active: wp.array(dtype=int),
            qp_A: wp.array3d(dtype=mat),
            qp_G: wp.array3d(dtype=mat),
            qp_mu: wp.array3d(dtype=real),
            qp_lam: wp.array3d(dtype=real),
            qp_coeff: wp.array3d(dtype=real),
            diag_blocks: wp.array2d(dtype=qmat),
        ):
            b, e, qp = wp.tid()
            if active[b] == 0 or m.alpha[b, e] <= real(0):
                return
            delta = mat()
            for nb in range(8):
                node = m.entities[e, nb]
                u, v, R, w = node_value(b, q[b, node], node, m, s, p)
                delta = delta + wp.outer(u, m.gradients[qp, nb])
            strain = p.log_stretch * m.strength[b, e] * a[b, m.channel[b, e]]
            A = local.inverse_active(strain, m.direction[b, e], m.kind[b, e])
            elastic = local.elastic_delta(delta, strain, m.direction[b, e], m.kind[b, e])
            G = wp.transpose(wp.inverse(eye + elastic))
            dv, nonlinear = local.volume_delta(elastic)
            young, nu = m.young[b, e], m.poisson[b, e]
            mu = young / (real(2) * (real(1) + nu))
            lam = young * nu / ((real(1) + nu) * (real(1) - real(2) * nu))
            coeff = lam * local.log1p(dv) - mu
            qp_A[b, e, qp] = A
            qp_G[b, e, qp] = G
            qp_mu[b, e, qp] = mu
            qp_lam[b, e, qp] = lam
            qp_coeff[b, e, qp] = coeff
            AT = wp.transpose(A)
            lam_minus_coeff = lam - coeff
            prefactor = m.alpha[b, e] * m.weights[b, e, qp] * p.dt * p.velocity_ref
            for nb in range(8):
                node = m.entities[e, nb]
                if m.mass[b, node] > real(0):
                    g = m.gradients[qp, nb]
                    a_v = AT * g
                    ga = G * a_v
                    K_nb = prefactor * (
                        mu * wp.dot(a_v, a_v) * eye + lam_minus_coeff * wp.outer(ga, ga)
                    )
                    wp.atomic_add(diag_blocks, b, node, K_nb)

        @wp.kernel(module=module, enable_backward=False)
        def fem_apply_qp(
            m: BatchedModel,
            p: Parameters,
            qp_A: wp.array3d(dtype=mat),
            qp_G: wp.array3d(dtype=mat),
            qp_mu: wp.array3d(dtype=real),
            qp_lam: wp.array3d(dtype=real),
            qp_coeff: wp.array3d(dtype=real),
            x: wp.array2d(dtype=qvec),
            active: wp.array(dtype=int),
            out: wp.array2d(dtype=qvec),
        ):
            b, e, qp = wp.tid()
            if active[b] == 0 or m.alpha[b, e] <= real(0):
                return
            dF = mat()
            dt_vref = p.dt * p.velocity_ref
            for nb in range(8):
                node = m.entities[e, nb]
                if m.mass[b, node] > real(0):
                    xv = x[b, node]
                    fv = m.free[b, node]
                    du = vec(
                        dt_vref * xv[0] * fv[0],
                        dt_vref * xv[1] * fv[1],
                        dt_vref * xv[2] * fv[2],
                    )
                    dF = dF + wp.outer(du, m.gradients[qp, nb])
            A = qp_A[b, e, qp]
            G = qp_G[b, e, qp]
            H = dF * A
            dP = (
                qp_mu[b, e, qp] * H
                + qp_lam[b, e, qp] * wp.ddot(G, H) * G
                - qp_coeff[b, e, qp] * G * wp.transpose(H) * G
            ) * wp.transpose(A)
            scale = m.alpha[b, e] * m.weights[b, e, qp]
            for nb in range(8):
                node = m.entities[e, nb]
                if m.mass[b, node] > real(0):
                    v_raw = scale * (dP * m.gradients[qp, nb])
                    contrib = qvec()
                    for d in range(3):
                        contrib[d] = row_scale(b, node, d, m, p) * v_raw[d]
                    wp.atomic_add(out, b, node, contrib)

        @wp.kernel(module=module, enable_backward=False)
        def fem_invert_blocks(
            m: BatchedModel,
            p: Parameters,
            diag_blocks: wp.array2d(dtype=qmat),
            node_blocks: wp.array3d(dtype=qvec),
            active: wp.array(dtype=int),
            threshold: real,
            inv_blocks: wp.array2d(dtype=qmat),
        ):
            b, i = wp.tid()
            if active[b] == 0:
                return
            B_mat = eye
            diag_fb = vec(real(1), real(1), real(1))
            if m.mass[b, i] > real(0):
                K_el = diag_blocks[b, i]
                fv = m.free[b, i]
                for r in range(3):
                    rs = row_scale(b, i, r, m, p)
                    nb_r = node_blocks[b, i, r]
                    for c in range(3):
                        val = rs * (K_el[r, c] * fv[c] - nb_r[c])
                        if r == c:
                            val = real(1) + val
                            diag_fb[r] = wp.max(wp.abs(val), real(1))
                        B_mat[r, c] = val
            scale = wp.sqrt(wp.ddot(B_mat, B_mat))
            safe = wp.isfinite(scale) and scale > real(0)
            normal = eye
            if safe:
                normal = B_mat / scale
                det = wp.determinant(normal)
                safe = wp.isfinite(det) and wp.abs(det) > threshold
            if safe:
                inv_blocks[b, i] = wp.inverse(normal) / scale
            else:
                inv_blocks[b, i] = mat(
                    real(1) / diag_fb[0], real(0), real(0),
                    real(0), real(1) / diag_fb[1], real(0),
                    real(0), real(0), real(1) / diag_fb[2],
                )

    # --- Analytic contact tangent for Spring2D and HexFEM3D (enable_backward=False) ---

    @wp.kernel(module=module, enable_backward=False)
    def analytic_build_contact(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        node_blocks: wp.array3d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        for r in range(Q):
            node_blocks[b, i, r] = qvec()
        if p.contact == 0 or m.mass[b, i] <= real(0):
            return
        u, v, R, omega = node_value(b, q[b, i], i, m, s, p)
        for face in range(m.contact_area.shape[2]):
            area = m.contact_area[b, i, face]
            if area <= real(0):
                continue
            x = m.reference[b, i] + u
            if wp.static(physics == "spring"):
                if m.legacy_contact != 0:
                    t = (m.terrain.plane_offset - x[1]) / p.width
                    depth = p.width * local.softplus(t)
                    gate = local.sigmoid(t)
                    normal = area * depth * gate
                    dnormal_dx1 = -area * gate * (gate + depth * (real(1) - gate) / p.width)
                    th = wp.tanh(v[0] / p.velocity_width)
                    dth_dv0 = (real(1) - th * th) / p.velocity_width
                    s0 = p.velocity_ref * m.free[b, i][0]
                    s1 = p.dt * p.velocity_ref * m.free[b, i][1]
                    dcf1_dz1 = dnormal_dx1 * s1
                    dcf0_dz1 = -p.friction * th * dcf1_dz1
                    dcf0_dz0 = -p.friction * normal * dth_dv0 * s0
                    r0 = node_blocks[b, i, 0]
                    r1 = node_blocks[b, i, 1]
                    r0[0] = r0[0] + dcf0_dz0
                    r0[1] = r0[1] + dcf0_dz1
                    r1[1] = r1[1] + dcf1_dz1
                    node_blocks[b, i, 0] = r0
                    node_blocks[b, i, 1] = r1
                else:
                    for col in range(D):
                        dv = vec()
                        dv[col] = p.velocity_ref * m.free[b, i][col]
                        col_f = base.contact_tangent(x, v, p.dt * dv, dv, area, m.terrain, p)
                        for r in range(D):
                            row_v = node_blocks[b, i, r]
                            row_v[col] = row_v[col] + col_f[r]
                            node_blocks[b, i, r] = row_v
            else:
                for col in range(D):
                    dv = vec()
                    dv[col] = p.velocity_ref * m.free[b, i][col]
                    col_f = base.contact_tangent(x, v, p.dt * dv, dv, area, m.terrain, p)
                    for r in range(D):
                        row_v = node_blocks[b, i, r]
                        row_v[col] = row_v[col] + col_f[r]
                        node_blocks[b, i, r] = row_v

    # --- Beam3D analytic Cosserat tangent & 6x6 nodal block preconditioner ---

    beam_analytic_blocks = None
    beam_analytic_contact = None
    beam_accumulate_diag_blocks = None
    beam_invert_blocks = None
    if physics == "beam":
        @wp.kernel(module=module, enable_backward=False)
        def beam_analytic_blocks(
            m: BatchedModel,
            s: BatchedState,
            p: Parameters,
            q: wp.array2d(dtype=qvec),
            a: wp.array2d(dtype=real),
            active: wp.array(dtype=int),
            rows: wp.array3d(dtype=lvec),
        ):
            b, e = wp.tid()
            if active[b] == 0:
                return
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, q[b, i], i, m, s, p)
            uj, vj, Rj, wj = node_value(b, q[b, j], j, m, s, p)
            r, mid, gamma = beam_data(b, e, ui, uj, Ri, Rj, a, m, p)
            E = m.extension[b, e]
            Bm = m.bending[b, e]
            Eg = E * gamma
            f = mid * Eg
            delta = m.h * m.axis[b, e] + uj - ui
            delta_over_h = delta / m.h
            inv = left_inverse(r)
            invT = wp.transpose(inv)
            half_r = real(0.5) * r
            Jl_half = left_jacobian(half_r)
            RiT = wp.transpose(Ri)
            M_mid = Jl_half * inv
            H = real(0.5) * Ri * M_mid * RiT
            ImHT = wp.transpose(eye - H)
            HT = wp.transpose(H)
            Br_over_h = (Bm * r) / m.h
            invT_Br_over_h = invT * Br_over_h
            moment = wp.cross(delta, f)
            K_u = (mid * E * wp.transpose(mid)) / m.h

            dt_vref = p.dt * p.velocity_ref
            rot_scale = dt_vref / m.h
            mi_pos = m.mass[b, i] > real(0)
            mj_pos = m.mass[b, j] > real(0)
            fi_free = m.free[b, i]
            fj_free = m.free[b, j]

            r0 = lvec()
            r1 = lvec()
            r2 = lvec()
            r3 = lvec()
            r4 = lvec()
            r5 = lvec()
            r6 = lvec()
            r7 = lvec()
            r8 = lvec()

            # Translational columns (0..2 for node i, 6..8 for node j)
            for c in range(3):
                ec = vec()
                ec[c] = real(1)
                df_u = K_u * ec
                dmom_u = wp.cross(ec, f) + wp.cross(delta, df_u)
                dti_u = ImHT * dmom_u
                dtj_u = HT * dmom_u
                if mi_pos:
                    si = -dt_vref * fi_free[c]
                    r0[c] = si * df_u[0]
                    r1[c] = si * df_u[1]
                    r2[c] = si * df_u[2]
                    r3[c] = si * dti_u[0]
                    r4[c] = si * dti_u[1]
                    r5[c] = si * dti_u[2]
                    r6[c] = si * dtj_u[0]
                    r7[c] = si * dtj_u[1]
                    r8[c] = si * dtj_u[2]
                if mj_pos:
                    sj = dt_vref * fj_free[c]
                    col_j = 6 + c
                    r0[col_j] = sj * df_u[0]
                    r1[col_j] = sj * df_u[1]
                    r2[col_j] = sj * df_u[2]
                    r3[col_j] = sj * dti_u[0]
                    r4[col_j] = sj * dti_u[1]
                    r5[col_j] = sj * dti_u[2]
                    r6[col_j] = sj * dtj_u[0]
                    r7[col_j] = sj * dtj_u[1]
                    r8[col_j] = sj * dtj_u[2]

            # Rotational columns for node i (cols 3..5)
            if mi_pos:
                Jl_phi_i = left_jacobian(p.dt * wi)
                for c in range(3):
                    ec = vec()
                    ec[c] = real(1)
                    dtheta_i = rot_scale * (Jl_phi_i * ec)
                    dr = inv * (RiT * (-dtheta_i))
                    dtheta_mid = (eye - H) * dtheta_i
                    dmid = skew(dtheta_mid) * mid
                    d_gamma = wp.transpose(dmid) * delta_over_h
                    df = dmid * Eg + mid * (E * d_gamma)
                    d_moment = wp.cross(delta, df)
                    d_inv = d_left_inverse(r, dr)
                    d_Jl_half = d_left_jacobian(half_r, real(0.5) * dr)
                    d_Ri = skew(dtheta_i) * Ri
                    dM_mid = d_Jl_half * inv + Jl_half * d_inv
                    d_H = real(0.5) * (
                        d_Ri * M_mid * RiT
                        + Ri * dM_mid * RiT
                        + Ri * M_mid * wp.transpose(d_Ri)
                    )
                    d_bend = d_Ri * invT_Br_over_h + Ri * (
                        wp.transpose(d_inv) * Br_over_h + invT * ((Bm * dr) / m.h)
                    )
                    d_HT_mom = wp.transpose(d_H) * moment
                    d_ti = ImHT * d_moment - d_HT_mom + d_bend
                    d_tj = HT * d_moment + d_HT_mom - d_bend
                    col = 3 + c
                    r0[col] = df[0]
                    r1[col] = df[1]
                    r2[col] = df[2]
                    r3[col] = d_ti[0]
                    r4[col] = d_ti[1]
                    r5[col] = d_ti[2]
                    r6[col] = d_tj[0]
                    r7[col] = d_tj[1]
                    r8[col] = d_tj[2]

            # Rotational columns for node j (cols 9..11)
            if mj_pos:
                Jl_phi_j = left_jacobian(p.dt * wj)
                for c in range(3):
                    ec = vec()
                    ec[c] = real(1)
                    dtheta_j = rot_scale * (Jl_phi_j * ec)
                    dr = inv * (RiT * dtheta_j)
                    dtheta_mid = H * dtheta_j
                    dmid = skew(dtheta_mid) * mid
                    d_gamma = wp.transpose(dmid) * delta_over_h
                    df = dmid * Eg + mid * (E * d_gamma)
                    d_moment = wp.cross(delta, df)
                    d_inv = d_left_inverse(r, dr)
                    d_Jl_half = d_left_jacobian(half_r, real(0.5) * dr)
                    dM_mid = d_Jl_half * inv + Jl_half * d_inv
                    d_H = real(0.5) * Ri * dM_mid * RiT
                    d_bend = Ri * (
                        wp.transpose(d_inv) * Br_over_h + invT * ((Bm * dr) / m.h)
                    )
                    d_HT_mom = wp.transpose(d_H) * moment
                    d_ti = ImHT * d_moment - d_HT_mom + d_bend
                    d_tj = HT * d_moment + d_HT_mom - d_bend
                    col = 9 + c
                    r0[col] = df[0]
                    r1[col] = df[1]
                    r2[col] = df[2]
                    r3[col] = d_ti[0]
                    r4[col] = d_ti[1]
                    r5[col] = d_ti[2]
                    r6[col] = d_tj[0]
                    r7[col] = d_tj[1]
                    r8[col] = d_tj[2]

            rows[b, e, 0] = r0
            rows[b, e, 1] = r1
            rows[b, e, 2] = r2
            rows[b, e, 3] = r3
            rows[b, e, 4] = r4
            rows[b, e, 5] = r5
            rows[b, e, 6] = r6
            rows[b, e, 7] = r7
            rows[b, e, 8] = r8

        @wp.kernel(module=module, enable_backward=False)
        def beam_analytic_contact(
            m: BatchedModel,
            s: BatchedState,
            p: Parameters,
            q: wp.array2d(dtype=qvec),
            active: wp.array(dtype=int),
            node_blocks: wp.array3d(dtype=qvec),
        ):
            b, i = wp.tid()
            if active[b] == 0:
                return
            nb0 = qvec()
            nb1 = qvec()
            nb2 = qvec()
            nb3 = qvec()
            nb4 = qvec()
            nb5 = qvec()
            if p.contact != 0 and m.mass[b, i] > real(0):
                u, v, R, omega = node_value(b, q[b, i], i, m, s, p)
                Jl_phi = left_jacobian(p.dt * omega)
                rot_vref = p.velocity_ref / m.h
                for face in range(m.contact_area.shape[2]):
                    area = m.contact_area[b, i, face]
                    if area <= real(0):
                        continue
                    r_off = R * m.offsets[face]
                    vel = v + wp.cross(omega, r_off)
                    x = m.reference[b, i] + u + r_off
                    cf, cd = base.contact(x, vel, area, m.terrain, p)
                    for col in range(6):
                        dx = vec()
                        dvel = vec()
                        dr = vec()
                        if col < 3:
                            dv = vec()
                            dv[col] = p.velocity_ref * m.free[b, i][col]
                            dx = p.dt * dv
                            dvel = dv
                        else:
                            dw = vec()
                            dw[col - 3] = rot_vref
                            dtheta = Jl_phi * (p.dt * dw)
                            dr = wp.cross(dtheta, r_off)
                            dx = dr
                            dvel = wp.cross(dw, r_off) + wp.cross(omega, dr)
                        dcf = base.contact_tangent(x, vel, dx, dvel, area, m.terrain, p)
                        dtau = wp.cross(dr, cf) + wp.cross(r_off, dcf)
                        nb0[col] = nb0[col] + dcf[0]
                        nb1[col] = nb1[col] + dcf[1]
                        nb2[col] = nb2[col] + dcf[2]
                        nb3[col] = nb3[col] + dtau[0]
                        nb4[col] = nb4[col] + dtau[1]
                        nb5[col] = nb5[col] + dtau[2]
            node_blocks[b, i, 0] = nb0
            node_blocks[b, i, 1] = nb1
            node_blocks[b, i, 2] = nb2
            node_blocks[b, i, 3] = nb3
            node_blocks[b, i, 4] = nb4
            node_blocks[b, i, 5] = nb5

        @wp.kernel(module=module, enable_backward=False)
        def beam_accumulate_diag_blocks(
            m: BatchedModel,
            p: Parameters,
            blocks: wp.array3d(dtype=lvec),
            active: wp.array(dtype=int),
            diag_blocks: wp.array2d(dtype=qmat),
        ):
            b, e = wp.tid()
            if active[b] == 0:
                return
            ni = int(m.entities[e, 0])
            nj = int(m.entities[e, 1])
            Bi = qmat()
            Bj = qmat()
            for r in range(6):
                rsi = -row_scale(b, ni, r, m, p)
                rsj = -row_scale(b, nj, r, m, p)
                row_i = blocks[b, e, r]
                row_j = blocks[b, e, r] if r < 3 else blocks[b, e, r + 3]
                sign_j = real(-1) if r < 3 else real(1)
                for c in range(6):
                    Bi[r, c] = rsi * row_i[c]
                    Bj[r, c] = rsj * sign_j * row_j[6 + c]
            wp.atomic_add(diag_blocks, b, ni, Bi)
            wp.atomic_add(diag_blocks, b, nj, Bj)

        @wp.kernel(module=module, enable_backward=False)
        def beam_invert_blocks(
            m: BatchedModel,
            p: Parameters,
            diag_blocks: wp.array2d(dtype=qmat),
            node_blocks: wp.array3d(dtype=qvec),
            active: wp.array(dtype=int),
            threshold: real,
            inv_blocks: wp.array2d(dtype=qmat),
        ):
            b, i = wp.tid()
            if active[b] == 0:
                return
            A = diag_blocks[b, i]
            diag_fb = qvec()
            frob_sq = real(0)
            for r in range(6):
                rs = row_scale(b, i, r, m, p)
                nb_r = node_blocks[b, i, r]
                for c in range(6):
                    val = A[r, c] - rs * nb_r[c]
                    if r == c:
                        val = real(1) + val
                        diag_fb[r] = wp.max(wp.abs(val), real(1))
                    A[r, c] = val
                    frob_sq = frob_sq + val * val
            scale = wp.sqrt(frob_sq)
            safe = wp.isfinite(scale) and scale > real(0)
            M = qmat()
            inv = qmat()
            if safe:
                inv_scale = real(1) / scale
                for r in range(6):
                    for c in range(6):
                        M[r, c] = A[r, c] * inv_scale
                        inv[r, c] = real(1) if r == c else real(0)
                for col in range(6):
                    piv_row = col
                    piv_abs = wp.abs(M[col, col])
                    for rr in range(col + 1, 6):
                        cand = wp.abs(M[rr, col])
                        if cand > piv_abs:
                            piv_abs = cand
                            piv_row = rr
                    if not wp.isfinite(piv_abs) or piv_abs <= threshold:
                        safe = False
                        break
                    if piv_row != col:
                        for cc in range(6):
                            tmp_m = M[col, cc]
                            M[col, cc] = M[piv_row, cc]
                            M[piv_row, cc] = tmp_m
                            tmp_i = inv[col, cc]
                            inv[col, cc] = inv[piv_row, cc]
                            inv[piv_row, cc] = tmp_i
                    inv_piv = real(1) / M[col, col]
                    for cc in range(6):
                        M[col, cc] = M[col, cc] * inv_piv
                        inv[col, cc] = inv[col, cc] * inv_piv
                    for rr in range(6):
                        if rr != col:
                            factor = M[rr, col]
                            if factor != real(0):
                                for cc in range(6):
                                    M[rr, cc] = M[rr, cc] - factor * M[col, cc]
                                    inv[rr, cc] = inv[rr, cc] - factor * inv[col, cc]
            if safe:
                inv_blocks[b, i] = inv / scale
            else:
                fb = qmat()
                for d in range(6):
                    fb[d, d] = real(1) / diag_fb[d]
                inv_blocks[b, i] = fb

    # --- Tangent apply, preconditioner, validity, commit, work, episode bookkeeping ---

    @wp.kernel(module=module, enable_backward=False)
    def apply_blocks(
        m: BatchedModel,
        p: Parameters,
        blocks: wp.array3d(dtype=lvec),
        x: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, e = wp.tid()
        if active[b] == 0:
            return
        v, value = gather(b, e, x, m), lvec()
        for r in range(L):
            scale = row_scale(b, m.entities[e, r // Q], r % Q, m, p)
            if wp.static(physics == "beam"):
                if r < 6:
                    dot_val = wp.dot(blocks[b, e, r], v)
                elif r < 9:
                    dot_val = -wp.dot(blocks[b, e, r - 6], v)
                else:
                    dot_val = wp.dot(blocks[b, e, r - 3], v)
            else:
                dot_val = wp.dot(blocks[b, e, r], v)
            value[r] = -scale * dot_val
        for nb in range(N):
            wp.atomic_add(out, b, m.entities[e, nb], part(value, nb))

    @wp.kernel(module=module, enable_backward=False)
    def apply_nodes(
        m: BatchedModel,
        p: Parameters,
        blocks: wp.array3d(dtype=qvec),
        x: wp.array2d(dtype=qvec),
        elastic: wp.array2d(dtype=qvec),
        y: wp.array2d(dtype=qvec),
        alpha: real,
        beta: real,
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        value = x[b, i] + elastic[b, i]
        elastic[b, i] = qvec()
        for r in range(Q):
            scale = row_scale(b, i, r, m, p)
            value[r] = value[r] - scale * wp.dot(blocks[b, i, r], x[b, i])
        result = alpha * value
        if beta != real(0):
            result = result + beta * y[b, i]
        out[b, i] = result

    @wp.kernel(module=module, enable_backward=False)
    def accumulate_diagonal(
        m: BatchedModel,
        p: Parameters,
        blocks: wp.array3d(dtype=lvec),
        active: wp.array(dtype=int),
        diagonal: wp.array2d(dtype=qvec),
    ):
        b, e, r = wp.tid()
        if active[b] == 0:
            return
        node, d = m.entities[e, r // Q], r % Q
        if wp.static(physics == "beam"):
            if r < 6:
                diag_entry = blocks[b, e, r][r]
            elif r < 9:
                diag_entry = -blocks[b, e, r - 6][r]
            else:
                diag_entry = blocks[b, e, r - 3][r]
        else:
            diag_entry = blocks[b, e, r][r]
        add = qvec()
        add[d] = -row_scale(b, node, d, m, p) * diag_entry
        wp.atomic_add(diagonal, b, node, add)

    @wp.kernel(module=module, enable_backward=False)
    def finalize_diagonal(
        m: BatchedModel,
        p: Parameters,
        blocks: wp.array3d(dtype=qvec),
        active: wp.array(dtype=int),
        diagonal: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        value = diagonal[b, i] + qvec()
        for d in range(Q):
            value[d] = wp.max(
                wp.abs(real(1) + value[d] - row_scale(b, i, d, m, p) * blocks[b, i, d][d]),
                real(1),
            )
        diagonal[b, i] = value

    @wp.kernel(module=module, enable_backward=False)
    def precondition(
        diagonal: wp.array2d(dtype=qvec),
        x: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        out[b, i] = wp.cw_div(x[b, i], diagonal[b, i])

    @wp.kernel(module=module, enable_backward=False)
    def apply_block_precond(
        inv_blocks: wp.array2d(dtype=qmat),
        x: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=qvec),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        out[b, i] = inv_blocks[b, i] * x[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def valid_nodes(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        bad: wp.array(dtype=int),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        for d in range(Q):
            if not wp.isfinite(q[b, i][d]):
                wp.atomic_max(bad, b, 1)
        if wp.static(physics == "beam"):
            u, v, R, w = node_value(b, q[b, i], i, m, s, p)
            if p.dt * p.dt * wp.dot(w, w) >= beam_max_step_rotation_squared:
                wp.atomic_max(bad, b, 1)

    @wp.kernel(module=module, enable_backward=False)
    def valid_entities(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        bad: wp.array(dtype=int),
    ):
        b, e = wp.tid()
        if active[b] == 0:
            return
        z = gather(b, e, q, m)
        metric = real(1)
        if wp.static(physics == "fem"):
            if m.alpha[b, e] > real(0):
                for qp in range(8):
                    F = eye
                    for a in range(8):
                        u, v, R, w = node_value(b, part(z, a), m.entities[e, a], m, s, p)
                        F = F + wp.outer(u, m.gradients[qp, a])
                    metric = wp.min(metric, wp.determinant(F))
                if metric <= p.min_J:
                    wp.atomic_max(bad, b, 1)
        else:
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            delta = m.reference[b, j] - m.reference[b, i] + uj - ui
            if wp.static(physics == "beam"):
                if m.mass[b, i] > real(0) and m.mass[b, j] > real(0):
                    metric = wp.length(delta) / m.h
                    cosine = (wp.trace(wp.transpose(Ri) * Rj) - real(1)) / real(2)
                    if metric <= beam_min_length_ratio or cosine <= wp.cos(
                        beam_max_relative_rotation
                    ):
                        wp.atomic_max(bad, b, 1)
            else:
                if m.stiffness[b, e] > real(0):
                    metric = wp.length(delta) / m.length[b, e]
                    if metric < m.min_length_ratio:
                        wp.atomic_max(bad, b, 1)

    @wp.kernel(module=module, enable_backward=False)
    def valid_cells(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        active: wp.array(dtype=int),
        bad: wp.array(dtype=int),
    ):
        b, c = wp.tid()
        if active[b] == 0:
            return
        if wp.static(physics == "spring"):
            if m.cell_alpha[b, c] > real(0):
                for a in range(4):
                    i, j, k_idx = (
                        int(m.cells[c, a]),
                        int(m.cells[c, (a + 1) % 4]),
                        int(m.cells[c, (a + 2) % 4]),
                    )
                    ui, vi, Ri, wi = node_value(b, q[b, i], i, m, s, p)
                    uj, vj, Rj, wj = node_value(b, q[b, j], j, m, s, p)
                    uk, vk, Rk, wk = node_value(b, q[b, k_idx], k_idx, m, s, p)
                    one = m.reference[b, j] - m.reference[b, i] + uj - ui
                    two = m.reference[b, k_idx] - m.reference[b, j] + uk - uj
                    if (one[0] * two[1] - one[1] * two[0]) / m.area_ref < m.min_area_ratio:
                        wp.atomic_max(bad, b, 1)

    @wp.kernel(module=module, enable_backward=False)
    def commit_nodes(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        code: wp.array(dtype=int),
        active: wp.array(dtype=int),
        out: BatchedState,
        work: wp.array2d(dtype=real),
        accumulate_travel: int,
        travel_x: wp.array(dtype=real),
    ):
        b, i = wp.tid()
        if active[b] == 0:
            return
        u = s.u[b, i] + vec()
        v = s.v[b, i] + vec()
        R = s.rotation[b, i] + mat()
        w = s.omega[b, i] + vec()
        if code[b] == ROOT_OK:
            u, v, R, w = node_value(b, q[b, i], i, m, s, p)
            cf, energy, diss = contact_value(b, i, q[b, i], m, s, p)
            wp.atomic_add(work, b, LEDGER_DISSIPATED, p.dt * diss)
            if accumulate_travel != 0 and m.mass[b, i] > real(0):
                wp.atomic_add(travel_x, b, m.mass[b, i] * p.dt * v[0])
        out.u[b, i] = u
        out.v[b, i] = v
        out.rotation[b, i] = R
        out.omega[b, i] = w

    @wp.kernel(module=module, enable_backward=False)
    def work_kernel(
        m: BatchedModel,
        s: BatchedState,
        p: Parameters,
        q: wp.array2d(dtype=qvec),
        a: wp.array2d(dtype=real),
        code: wp.array(dtype=int),
        active: wp.array(dtype=int),
        work: wp.array2d(dtype=real),
    ):
        b, e = wp.tid()
        if active[b] == 0 or code[b] != ROOT_OK:
            return
        z, change, diss = gather(b, e, q, m), real(0), real(0)
        if wp.static(physics == "spring"):
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            d = m.reference[b, j] - m.reference[b, i] + uj - ui
            length = wp.sqrt(wp.dot(d, d) + spring_length_floor)
            old = m.length[b, e] * wp.exp(amount(b, e, s.actuator, m))
            da = amount_change(b, e, s.actuator, a, m)
            dp = old * local.expm1(da)
            change = m.stiffness[b, e] * dp * (real(0.5) * dp - (length - old))
            speed = wp.dot(vj - vi, d / length)
            diss = p.dt * m.damping[b, e] * speed * speed
            wp.atomic_add(work, b, LEDGER_WORK_SIGNED, change)
            wp.atomic_add(work, b, LEDGER_WORK_POSITIVE, positive_work(change))
        elif wp.static(physics == "beam"):
            i, j = int(m.entities[e, 0]), int(m.entities[e, 1])
            ui, vi, Ri, wi = node_value(b, part(z, 0), i, m, s, p)
            uj, vj, Rj, wj = node_value(b, part(z, 1), j, m, s, p)
            r, mid, gamma = beam_data(b, e, ui, uj, Ri, Rj, s.actuator, m, p)
            da = amount_change(b, e, s.actuator, a, m)
            dp = wp.exp(p.log_stretch * amount(b, e, s.actuator, m)) * local.expm1(
                p.log_stretch * da
            )
            dg = dp * m.axis[b, e]
            change = m.h * (
                real(0.5) * wp.dot(dg, m.extension[b, e] * dg)
                - wp.dot(gamma, m.extension[b, e] * dg)
            )
            wp.atomic_add(work, b, LEDGER_WORK_SIGNED, change)
            wp.atomic_add(work, b, LEDGER_WORK_POSITIVE, positive_work(change))
        else:
            if m.alpha[b, e] > real(0):
                old = p.log_stretch * m.strength[b, e] * s.actuator[b, m.channel[b, e]]
                new = p.log_stretch * m.strength[b, e] * a[b, m.channel[b, e]]
                for qp in range(8):
                    delta = mat()
                    for nb in range(8):
                        u, v, R, w = node_value(b, part(z, nb), m.entities[e, nb], m, s, p)
                        delta = delta + wp.outer(u, m.gradients[qp, nb])
                    value = (
                        m.alpha[b, e]
                        * m.weights[b, e, qp]
                        * local.strain_work(
                            delta,
                            m.young[b, e],
                            m.poisson[b, e],
                            old,
                            new,
                            m.direction[b, e],
                            m.kind[b, e],
                        )
                    )
                    wp.atomic_add(work, b, LEDGER_WORK_SIGNED, value)
                    wp.atomic_add(work, b, LEDGER_WORK_POSITIVE, positive_work(value))
        wp.atomic_add(work, b, LEDGER_DISSIPATED, diss)

    @wp.kernel(module=module, enable_backward=False)
    def finish_state(
        s: BatchedState,
        a: wp.array2d(dtype=real),
        p: Parameters,
        code: wp.array(dtype=int),
        work: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        out: BatchedState,
    ):
        b = wp.tid()
        if active[b] == 0:
            return
        if code[b] == ROOT_OK:
            for c in range(a.shape[1]):
                out.actuator[b, c] = a[b, c]
            for i in range(WORK_INCREMENT_WIDTH):
                out.ledger[b, i] = s.ledger[b, i] + work[b, i]
            out.ledger[b, LEDGER_TIME] = s.ledger[b, LEDGER_TIME] + p.dt
        else:
            for c in range(a.shape[1]):
                out.actuator[b, c] = s.actuator[b, c]
            for i in range(LEDGER_WIDTH):
                out.ledger[b, i] = s.ledger[b, i]
            active[b] = 0
        out.status[b] = code[b]

    @wp.kernel(module=module, enable_backward=False)
    def copy_state_masked(
        src: BatchedState,
        dst: BatchedState,
        mask: wp.array(dtype=int),
    ):
        b, i = wp.tid()
        if mask[b] == 0:
            return
        if i < src.u.shape[1]:
            dst.u[b, i] = src.u[b, i]
            dst.v[b, i] = src.v[b, i]
            dst.rotation[b, i] = src.rotation[b, i]
            dst.omega[b, i] = src.omega[b, i]
        if i < src.actuator.shape[1]:
            dst.actuator[b, i] = src.actuator[b, i]
        if i < LEDGER_WIDTH:
            dst.ledger[b, i] = src.ledger[b, i]
        if i == 0:
            dst.status[b] = src.status[b]

    @wp.kernel(module=module, enable_backward=False)
    def reset_state_masked(
        dst: BatchedState,
        mask: wp.array(dtype=int),
    ):
        b, i = wp.tid()
        if mask[b] == 0:
            return
        if i < dst.u.shape[1]:
            dst.u[b, i] = vec()
            dst.v[b, i] = vec()
            dst.rotation[b, i] = eye
            dst.omega[b, i] = vec()
        if i < dst.actuator.shape[1]:
            dst.actuator[b, i] = real(0)
        if i < LEDGER_WIDTH:
            dst.ledger[b, i] = real(0)
        if i == 0:
            dst.status[b] = 0

    @wp.kernel(module=module, enable_backward=False)
    def advance_clock(
        clock: wp.array(dtype=int),
        total_steps: int,
        active: wp.array(dtype=int),
        condition: wp.array(dtype=int),
    ):
        step_now = clock[0] + 1
        clock[0] = step_now
        if step_now >= total_steps:
            condition[0] = 0
            return
        any_live = int(0)
        for b in range(active.shape[0]):
            if active[b] != 0:
                any_live = 1
        condition[0] = any_live

    @wp.kernel(module=module, enable_backward=False)
    def pack_observations(
        s: BatchedState,
        action_mask: wp.array2d(dtype=real),
        obs: wp.array2d(dtype=real),
    ):
        b, i = wp.tid()
        n_nodes = s.u.shape[1]
        n_ch = s.actuator.shape[1]
        n_act = action_mask.shape[1]
        off_v = n_nodes * D
        off_R = off_v + n_nodes * D
        off_w = off_R + n_nodes * D * D
        off_a = off_w + n_nodes * D
        off_l = off_a + n_ch
        off_m = off_l + LEDGER_WIDTH
        if i < n_nodes:
            u = s.u[b, i]
            v = s.v[b, i]
            R = s.rotation[b, i]
            w = s.omega[b, i]
            for d in range(D):
                obs[b, i * D + d] = u[d]
                obs[b, off_v + i * D + d] = v[d]
                obs[b, off_w + i * D + d] = w[d]
                for d2 in range(D):
                    obs[b, off_R + (i * D + d) * D + d2] = R[d, d2]
        if i < n_ch:
            obs[b, off_a + i] = s.actuator[b, i]
        if i < LEDGER_WIDTH:
            obs[b, off_l + i] = s.ledger[b, i]
        if i < n_act:
            obs[b, off_m + i] = action_mask[b, i]

    return SimpleNamespace(**locals())


class BatchedSolidSolver:
    """True batched multi-env GPU/CPU solver for Spring2D, Beam3D, and HexFEM3D."""

    def __init__(
        self,
        template: SolidBundle,
        num_envs: int,
        *,
        device: str | wp.Device = "cuda:0",
        substeps: int = 40,
        settling_steps: int = 800,
        action_mask: HostArray | None = None,
        observation_size: int | None = None,
    ) -> None:
        wp.init()
        self.device = wp.get_device(device)
        self.num_envs = int(num_envs)
        self.config: SolidConfig = template.config
        self.physics = self.config.physics
        self.precision = template.precision
        self.dtype = np.dtype(self.precision)
        self.substeps = int(substeps)
        self.settling_steps = int(settling_steps)

        self.k = k = batched_solid_kernels(self.physics, self.precision)
        self.it = batched_iteration_kernels(self.config.dim, self.precision, k.Q)
        self.n = len(template.fields["reference"])
        self.ne = len(template.fields["entities"])
        self.nc = len(template.fields["cells"])
        self.channels = int(template.channels)

        B, n, ne, D, Q, L = self.num_envs, self.n, self.ne, k.D, k.Q, k.L

        # Build Parameters struct matching SolidDeviceModel exactly
        from ..numerics.policy import LINEAR_ACCEPTANCE_EPS_FACTOR, LINEAR_ACCEPTANCE_RTOL_FACTOR

        p = self.parameters = k.Parameters()
        cfg = self.config
        p.shape, p.origin = k.base.ivec(*cfg.grid_shape), k.vec(*cfg.origin)
        p.h, p.dt, p.gravity, p.axis = template.h, cfg.dt, cfg.gravity, cfg.vertical_axis
        p.velocity_ref, p.tau, p.log_stretch = cfg.velocity_ref, cfg.actuator_tau, cfg.max_log_stretch
        p.min_J, p.contact, p.stiffness = cfg.min_J, int(cfg.contact_enabled), cfg.contact_stiffness
        p.width, p.friction, p.velocity_width = cfg.contact_width, cfg.friction, cfg.friction_width
        p.atol = cfg.atol64 if self.precision == "float64" else cfg.atol32
        rt = cfg.linear_rtol64 if self.precision == "float64" else cfg.linear_rtol32
        p.linear_limit = (
            LINEAR_ACCEPTANCE_RTOL_FACTOR * rt
            + LINEAR_ACCEPTANCE_EPS_FACTOR * np.finfo(self.precision).eps
        )
        p.max_newton, p.max_backtracks, p.armijo = cfg.max_newton, cfg.max_backtracks, cfg.armijo

        # Allocate BatchedModel (replicated from template)
        self.model = k.BatchedModel()
        for name, value in template.fields.items():
            wp_dtype = self._field_dtype(name)
            arr = np.asarray(value)
            if name in _SHARED_MODEL_FIELDS:
                setattr(self.model, name, wp.array(arr, dtype=wp_dtype, device=self.device))
            else:
                batched = np.broadcast_to(arr[None, ...], (B,) + arr.shape).copy()
                setattr(self.model, name, wp.array(batched, dtype=wp_dtype, device=self.device))

        self.model.h, self.model.area_ref = template.h, template.area_ref
        self.model.min_length_ratio, self.model.min_area_ratio = (
            cfg.min_length_ratio,
            cfg.min_area_ratio,
        )
        self.model.legacy_contact = int(
            self.physics == "spring" and cfg.legacy_spring_contact and template.terrain is None
        )
        self.model.terrain = terrain_struct(template, k, self.device)

        # Allocate BatchedStates: working, output, saved_reset
        self.working = self._alloc_state()
        self.output = self._alloc_state()
        self.saved_reset = self._alloc_state()
        self.launch_state_size = max(n, self.channels, LEDGER_WIDTH)

        # Solver workspaces
        for name in (
            "q",
            "guess",
            "residual",
            "trial_q",
            "trial_r",
            "delta",
            "rhs",
            "linear_ax",
            "tangent_force",
            "force_buffer",
            "diagonal",
        ):
            setattr(self, name, wp.zeros((B, n), dtype=k.qvec, device=self.device))

        self.command = wp.zeros((B, self.channels), dtype=k.real, device=self.device)
        self.zero_command = wp.zeros((B, self.channels), dtype=k.real, device=self.device)
        self.next_a = wp.zeros((B, self.channels), dtype=k.real, device=self.device)
        self.work = wp.zeros((B, WORK_INCREMENT_WIDTH), dtype=k.real, device=self.device)
        self.travel_x = wp.zeros(B, dtype=k.real, device=self.device)

        self.norm = wp.zeros(B, dtype=k.real, device=self.device)
        self.residual_norm = wp.zeros(B, dtype=k.real, device=self.device)
        self.max_linear = wp.zeros(B, dtype=k.real, device=self.device)
        self.sums = wp.zeros((B, 2), dtype=k.real, device=self.device)

        self.bad = wp.zeros(B, dtype=int, device=self.device)
        self.code = wp.zeros(B, dtype=int, device=self.device)
        self.newton_cond = wp.zeros(B, dtype=int, device=self.device)
        self.line_cond = wp.zeros(B, dtype=int, device=self.device)
        self.accepted = wp.zeros(B, dtype=int, device=self.device)
        self.counts = wp.zeros((B, NEWTON_COUNT_WIDTH), dtype=int, device=self.device)
        self.lane_active = wp.zeros(B, dtype=int, device=self.device)
        self.reset_mask_dev = wp.zeros(B, dtype=int, device=self.device)

        self.any_newton = wp.zeros(1, dtype=int, device=self.device)
        self.any_line = wp.zeros(1, dtype=int, device=self.device)
        self.clock = wp.zeros(1, dtype=int, device=self.device)
        self.ep_cond = wp.zeros(1, dtype=int, device=self.device)

        # Element & node tangent block buffers
        self.node_blocks = wp.zeros((B, n, Q), dtype=k.qvec, device=self.device)
        self.block_inv_threshold = k.real(64 * np.finfo(self.precision).eps)
        if self.physics == "beam":
            self.blocks = wp.zeros((B, ne, 9), dtype=k.lvec, device=self.device)
            self.diag_blocks = wp.zeros((B, n), dtype=k.qmat, device=self.device)
            self.inv_blocks = wp.zeros((B, n), dtype=k.qmat, device=self.device)
        elif self.physics == "fem":
            self.qp_A = wp.zeros((B, ne, 8), dtype=k.mat, device=self.device)
            self.qp_G = wp.zeros((B, ne, 8), dtype=k.mat, device=self.device)
            self.qp_mu = wp.zeros((B, ne, 8), dtype=k.real, device=self.device)
            self.qp_lam = wp.zeros((B, ne, 8), dtype=k.real, device=self.device)
            self.qp_coeff = wp.zeros((B, ne, 8), dtype=k.real, device=self.device)
            self.diag_blocks = wp.zeros((B, n), dtype=k.qmat, device=self.device)
            self.inv_blocks = wp.zeros((B, n), dtype=k.qmat, device=self.device)
        else:
            self.blocks = wp.zeros((B, ne, L), dtype=k.lvec, device=self.device)

        self.gmres = BatchedAdaptiveGMRES(
            B,
            n,
            k.qvec,
            self.device,
            restart=cfg.restart,
            tol=rt,
            atol=0.0,
            maxiter=cfg.restart * cfg.max_restarts,
        )

        # Packed observation buffer
        mask_arr = (
            np.ones((B, self.channels), dtype=self.dtype)
            if action_mask is None
            else (
                np.broadcast_to(np.asarray(action_mask, dtype=self.dtype)[None, :], (B, len(action_mask))).copy()
                if np.asarray(action_mask).ndim == 1
                else np.asarray(action_mask, dtype=self.dtype).copy()
            )
        )
        self.action_mask_dev = wp.array(mask_arr, dtype=k.real, device=self.device)
        raw_obs = n * (3 * D + D * D) + self.channels + LEDGER_WIDTH + mask_arr.shape[1]
        self.obs_size = raw_obs if observation_size is None else int(observation_size)
        self.obs_buf = wp.zeros((B, self.obs_size), dtype=k.real, device=self.device)
        self.obs_launch_n = max(n, self.channels, LEDGER_WIDTH, mask_arr.shape[1])

        # Per-lane mass sum on host for reward normalization
        self.mass_sum = np.full(B, float(np.sum(template.fields["mass"])), dtype=np.float64)

        self._step_graph = None
        self._settle_graph = None

    def _field_dtype(self, name: str):
        k = self.k
        if name in _INT_FIELDS:
            return int
        if name in _VEC_FIELDS:
            return k.vec
        if name in _MAT_FIELDS:
            return k.mat
        return k.real

    def _alloc_state(self):
        k, B, n = self.k, self.num_envs, self.n
        s = k.BatchedState()
        s.u = wp.zeros((B, n), dtype=k.vec, device=self.device)
        s.v = wp.zeros((B, n), dtype=k.vec, device=self.device)
        s.rotation = wp.zeros((B, n), dtype=k.mat, device=self.device)
        s.omega = wp.zeros((B, n), dtype=k.vec, device=self.device)
        s.actuator = wp.zeros((B, self.channels), dtype=k.real, device=self.device)
        s.ledger = wp.zeros((B, LEDGER_WIDTH), dtype=k.real, device=self.device)
        s.status = wp.zeros(B, dtype=int, device=self.device)
        return s

    def _launch(self, kernel: wp.Kernel, dim, *args) -> None:
        wp.launch(kernel, dim=dim, inputs=list(args), device=self.device, record_tape=False)

    # --- One batched backward-Euler substep ---

    def _evaluate(self, q: wp.array, out: wp.array, active: wp.array) -> None:
        B, n, ne, k = self.num_envs, self.n, self.ne, self.k
        if self.physics == "fem":
            self._launch(
                k.fem_force_qp, (B, ne, 8), self.model, self.working, self.parameters, q, self.next_a, active, self.force_buffer
            )
        else:
            self._launch(
                k.force_kernel, (B, ne), self.model, self.working, self.parameters, q, self.next_a, active, self.force_buffer
            )
        self._launch(
            k.node_residual, (B, n), self.model, self.working, self.parameters, q, self.force_buffer, active, out
        )

    def _validity(self, q: wp.array, active: wp.array) -> None:
        B, n, ne, k = self.num_envs, self.n, self.ne, self.k
        self.bad.zero_()
        self._launch(k.valid_nodes, (B, n), self.model, self.working, self.parameters, q, active, self.bad)
        self._launch(k.valid_entities, (B, ne), self.model, self.working, self.parameters, q, active, self.bad)
        if self.physics == "spring":
            self._launch(k.valid_cells, (B, self.nc), self.model, self.working, self.parameters, q, active, self.bad)

    def _inspect(self, q: wp.array, r: wp.array, active: wp.array) -> None:
        self._validity(q, active)
        wp.launch(
            self.it.maximum,
            dim=(self.num_envs, 128),
            block_dim=128,
            inputs=[r, active, self.gmres.live_counts, self.norm, self.bad],
            device=self.device,
            record_tape=False,
        )

    def _refresh_linearization(self, active: wp.array) -> None:
        B, n, ne, k = self.num_envs, self.n, self.ne, self.k
        if self.physics == "beam":
            self._launch(
                k.beam_analytic_blocks,
                (B, ne),
                self.model,
                self.working,
                self.parameters,
                self.q,
                self.next_a,
                active,
                self.blocks,
            )
            self._launch(
                k.beam_analytic_contact,
                (B, n),
                self.model,
                self.working,
                self.parameters,
                self.q,
                active,
                self.node_blocks,
            )
            self._launch(k.zero_qmat, (B, n), active, self.diag_blocks)
            self._launch(
                k.beam_accumulate_diag_blocks,
                (B, ne),
                self.model,
                self.parameters,
                self.blocks,
                active,
                self.diag_blocks,
            )
            self._launch(
                k.beam_invert_blocks,
                (B, n),
                self.model,
                self.parameters,
                self.diag_blocks,
                self.node_blocks,
                active,
                self.block_inv_threshold,
                self.inv_blocks,
            )
        elif self.physics == "fem":
            self._launch(k.zero_qmat, (B, n), active, self.diag_blocks)
            self._launch(
                k.fem_cache_qp,
                (B, ne, 8),
                self.model,
                self.working,
                self.parameters,
                self.q,
                self.next_a,
                active,
                self.qp_A,
                self.qp_G,
                self.qp_mu,
                self.qp_lam,
                self.qp_coeff,
                self.diag_blocks,
            )
            self._launch(
                k.analytic_build_contact,
                (B, n),
                self.model,
                self.working,
                self.parameters,
                self.q,
                active,
                self.node_blocks,
            )
            self._launch(
                k.fem_invert_blocks,
                (B, n),
                self.model,
                self.parameters,
                self.diag_blocks,
                self.node_blocks,
                active,
                self.block_inv_threshold,
                self.inv_blocks,
            )
        else:
            self._launch(
                k.analytic_build_blocks,
                (B, ne, k.L),
                self.model,
                self.working,
                self.parameters,
                self.q,
                self.next_a,
                active,
                self.blocks,
            )
            self._launch(
                k.analytic_build_contact,
                (B, n),
                self.model,
                self.working,
                self.parameters,
                self.q,
                active,
                self.node_blocks,
            )
            self._launch(k.zero_qvec, (B, n), active, self.diagonal)
            self._launch(k.accumulate_diagonal, (B, ne, k.L), self.model, self.parameters, self.blocks, active, self.diagonal)
            self._launch(k.finalize_diagonal, (B, n), self.model, self.parameters, self.node_blocks, active, self.diagonal)

    def _matvec(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float, active: wp.array) -> None:
        B, n, ne, k = self.num_envs, self.n, self.ne, self.k
        if self.physics == "fem":
            self._launch(
                k.fem_apply_qp,
                (B, ne, 8),
                self.model,
                self.parameters,
                self.qp_A,
                self.qp_G,
                self.qp_mu,
                self.qp_lam,
                self.qp_coeff,
                x,
                active,
                self.tangent_force,
            )
        else:
            self._launch(k.apply_blocks, (B, ne), self.model, self.parameters, self.blocks, x, active, self.tangent_force)
        self._launch(
            k.apply_nodes,
            (B, n),
            self.model,
            self.parameters,
            self.node_blocks,
            x,
            self.tangent_force,
            y,
            k.real(alpha),
            k.real(beta),
            active,
            z,
        )

    def _precond(self, x: wp.array, out: wp.array, active: wp.array) -> None:
        if self.physics in ("fem", "beam"):
            self._launch(self.k.apply_block_precond, (self.num_envs, self.n), self.inv_blocks, x, active, out)
        else:
            self._launch(self.k.precondition, (self.num_envs, self.n), self.diagonal, x, active, out)

    def _substep_body(self, command_arr: wp.array, accumulate_travel: int) -> None:
        B, n, ne, k, it = self.num_envs, self.n, self.ne, self.k, self.it

        self._launch(k.actuator, (B, self.channels), self.working, command_arr, self.parameters, self.lane_active, self.next_a)
        self._launch(k.prepare_guess, (B, n), self.model, self.working, self.parameters, self.lane_active, self.guess)
        wp.copy(self.q, self.guess)
        self._validity(self.q, self.lane_active)
        live = self.gmres.live_counts
        self._launch(it.fallback, (B, n), self.q, self.lane_active, live, self.bad)
        self._evaluate(self.q, self.residual, self.lane_active)
        self._inspect(self.q, self.residual, self.lane_active)
        self.max_linear.zero_()
        self.any_newton.zero_()
        self._launch(
            it.initialize,
            B,
            self.norm,
            self.bad,
            self.working.status,
            self.lane_active,
            self.parameters,
            self.code,
            self.counts,
            self.newton_cond,
            self.residual_norm,
            self.any_newton,
        )

        def line_body() -> None:
            self._launch(it.candidate, (B, n), self.q, self.delta, self.counts, self.line_cond, live, self.trial_q)
            self._evaluate(self.trial_q, self.trial_r, self.line_cond)
            self._inspect(self.trial_q, self.trial_r, self.line_cond)
            self.any_line.zero_()
            self._launch(
                it.assess,
                B,
                self.norm,
                self.bad,
                self.parameters,
                self.residual_norm,
                self.code,
                self.counts,
                self.line_cond,
                self.accepted,
                self.any_line,
            )
            self._launch(it.accept, (B, n), self.trial_q, self.trial_r, self.accepted, live, self.q, self.residual)

        def newton_body() -> None:
            self._launch(it.negate, (B, n), self.residual, self.newton_cond, live, self.rhs)
            self._refresh_linearization(self.newton_cond)
            self.gmres.solve(self._matvec, self._precond, self.rhs, self.delta, self.newton_cond)
            self._matvec(self.delta, self.linear_ax, self.linear_ax, 1.0, 0.0, self.newton_cond)
            wp.launch(
                it.linear_error,
                dim=(B, 128),
                block_dim=128,
                inputs=[self.linear_ax, self.rhs, self.newton_cond, live, self.sums],
                device=self.device,
                record_tape=False,
            )
            self.any_line.zero_()
            self._launch(
                it.start_linesearch,
                B,
                self.sums,
                self.parameters,
                self.code,
                self.counts,
                self.newton_cond,
                self.line_cond,
                self.accepted,
                self.max_linear,
                self.any_line,
            )
            wp.capture_while(self.any_line, line_body)
            self.any_newton.zero_()
            self._launch(
                it.finish_iteration,
                B,
                self.residual_norm,
                self.parameters,
                self.code,
                self.counts,
                self.newton_cond,
                self.any_newton,
            )

        wp.capture_while(self.any_newton, newton_body)

        self.work.zero_()
        self._launch(
            k.commit_nodes,
            (B, n),
            self.model,
            self.working,
            self.parameters,
            self.q,
            self.code,
            self.lane_active,
            self.output,
            self.work,
            accumulate_travel,
            self.travel_x,
        )
        self._launch(
            k.work_kernel,
            (B, ne),
            self.model,
            self.working,
            self.parameters,
            self.q,
            self.next_a,
            self.code,
            self.lane_active,
            self.work,
        )
        self._launch(
            k.finish_state,
            B,
            self.working,
            self.next_a,
            self.parameters,
            self.code,
            self.work,
            self.lane_active,
            self.output,
        )
        self._launch(k.copy_state_masked, (B, self.launch_state_size), self.output, self.working, self.lane_active)

    def _run_loop_program(self, total_steps: int, command_arr: wp.array, accumulate_travel: int) -> None:
        self.clock.zero_()
        self.ep_cond.fill_(1 if total_steps > 0 else 0)
        if accumulate_travel != 0:
            self.travel_x.zero_()

        def ep_body() -> None:
            self._substep_body(command_arr, accumulate_travel)
            self._launch(self.k.advance_clock, 1, self.clock, total_steps, self.lane_active, self.ep_cond)

        wp.capture_while(self.ep_cond, ep_body)
        self._launch(
            self.k.pack_observations,
            (self.num_envs, self.obs_launch_n),
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )

    def _compile_graphs(self) -> None:
        if not self.device.is_cuda:
            return
        # Preload all modules before CUDA graph capture
        for mod in (self.k.module, self.it.module, self.gmres.k.module):
            wp.load_module(module=wp.get_module(mod), device=self.device)
        if self._step_graph is None:
            with wp.ScopedCapture(device=self.device) as cap:
                self._run_loop_program(self.substeps, self.command, 1)
            self._step_graph = cap.graph
        if self._settle_graph is None and self.settling_steps > 0:
            with wp.ScopedCapture(device=self.device) as cap:
                self._run_loop_program(self.settling_steps, self.zero_command, 0)
            self._settle_graph = cap.graph

    # --- Public batched API ---

    def upload_designs(self, indices: Sequence[int], field_list: Sequence[FieldArrays]) -> None:
        """Update per-lane model arrays in place without reallocating or recapturing graphs."""
        if not indices:
            return
        idx = list(indices)
        is_full = len(idx) == self.num_envs and idx == list(range(self.num_envs))
        for name in _BATCHED_MODEL_FIELDS:
            dev_arr = getattr(self.model, name)
            if dev_arr.size == 0:
                continue
            wp_dtype = self._field_dtype(name)
            if is_full:
                stacked = np.stack([f[name] for f in field_list], axis=0)
                wp.copy(dev_arr, wp.array(stacked, dtype=wp_dtype, device="cpu"))
            else:
                for b, fields in zip(idx, field_list):
                    wp.copy(dev_arr[b], wp.array(fields[name], dtype=wp_dtype, device="cpu"))
        for b, fields in zip(idx, field_list):
            self.mass_sum[b] = float(np.sum(fields["mass"]))

    def set_action_masks(self, indices: Sequence[int], masks: Sequence[HostArray]) -> None:
        """Update per-lane action masks on device in place."""
        if not indices:
            return
        idx = list(indices)
        if len(idx) == self.num_envs and idx == list(range(self.num_envs)):
            stacked = np.stack([np.asarray(m, dtype=self.dtype) for m in masks], axis=0)
            wp.copy(self.action_mask_dev, wp.array(stacked, dtype=self.k.real, device="cpu"))
        else:
            for b, m in zip(idx, masks):
                wp.copy(self.action_mask_dev[b], wp.array(np.asarray(m, dtype=self.dtype), dtype=self.k.real, device="cpu"))

    def settle(self, mask: HostArray) -> tuple[HostArray, HostArray, HostArray]:
        """Reset masked lanes to undeformed rest state, run settling, and save reset states.

        Returns ``(obs, status, ledger)`` for all ``B`` lanes.
        """
        mask_i32 = np.asarray(mask, dtype=np.int32)
        wp.copy(self.reset_mask_dev, wp.array(mask_i32, dtype=int, device="cpu"))
        wp.copy(self.lane_active, self.reset_mask_dev)
        self._launch(
            self.k.reset_state_masked,
            (self.num_envs, self.launch_state_size),
            self.working,
            self.reset_mask_dev,
        )
        if self.settling_steps > 0:
            if self.device.is_cuda:
                self._compile_graphs()
                wp.capture_launch(self._settle_graph)
            else:
                self._run_loop_program(self.settling_steps, self.zero_command, 0)
        else:
            self._launch(
                self.k.pack_observations,
                (self.num_envs, self.obs_launch_n),
                self.working,
                self.action_mask_dev,
                self.obs_buf,
            )
        # Save settled state for fast GPU autoreset
        self._launch(
            self.k.copy_state_masked,
            (self.num_envs, self.launch_state_size),
            self.working,
            self.saved_reset,
            self.reset_mask_dev,
        )
        obs = self.obs_buf.numpy()
        status = self.working.status.numpy()
        ledger = self.working.ledger.numpy()
        return obs, status, ledger

    def autoreset(self, mask: HostArray) -> tuple[HostArray, HostArray]:
        """Restore saved settled states on GPU for masked lanes (zero re-settling)."""
        mask_i32 = np.asarray(mask, dtype=np.int32)
        wp.copy(self.reset_mask_dev, wp.array(mask_i32, dtype=int, device="cpu"))
        self._launch(
            self.k.copy_state_masked,
            (self.num_envs, self.launch_state_size),
            self.saved_reset,
            self.working,
            self.reset_mask_dev,
        )
        self._launch(
            self.k.pack_observations,
            (self.num_envs, self.obs_launch_n),
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )
        return self.obs_buf.numpy(), self.working.ledger.numpy()

    def step(
        self, commands: HostArray, active_mask: HostArray
    ) -> tuple[HostArray, HostArray, HostArray, HostArray]:
        """Advance active lanes by one control interval (``substeps`` backward-Euler steps).

        Returns ``(obs, status, travel_x_weighted, ledger)``.
        """
        cmd = np.asarray(commands, dtype=self.dtype)
        act_i32 = np.asarray(active_mask, dtype=np.int32)
        wp.copy(self.command, wp.array(cmd, dtype=self.k.real, device="cpu"))
        wp.copy(self.lane_active, wp.array(act_i32, dtype=int, device="cpu"))
        if self.device.is_cuda:
            self._compile_graphs()
            wp.capture_launch(self._step_graph)
        else:
            self._run_loop_program(self.substeps, self.command, 1)
        obs = self.obs_buf.numpy()
        status = self.working.status.numpy()
        travel_x = self.travel_x.numpy()
        ledger = self.working.ledger.numpy()
        return obs, status, travel_x, ledger

    def download_observations(self) -> HostArray:
        """Pack and download current observations for all lanes."""
        self._launch(
            self.k.pack_observations,
            (self.num_envs, self.obs_launch_n),
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )
        return self.obs_buf.numpy()

    def download_lane_state(self, lane: int) -> dict[str, HostArray]:
        """Download one lane's nodal state (used only for rendering)."""
        return {
            "u": self.working.u[lane].numpy(),
            "v": self.working.v[lane].numpy(),
            "rotation": self.working.rotation[lane].numpy(),
            "omega": self.working.omega[lane].numpy(),
            "actuator": self.working.actuator[lane].numpy(),
            "ledger": self.working.ledger[lane].numpy(),
            "status": np.asarray([int(self.working.status.numpy()[lane])], dtype=np.int32),
        }

    def close(self) -> None:
        self._step_graph = None
        self._settle_graph = None
