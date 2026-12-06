"""Batched multi-environment forward MPM solver (MPM2D, MPM3D).

Direct multi-environment mirror of ``kernels.py``, ``linearization.py``,
``step.py``, and ``episode.py`` operating over a leading batch dimension ``B``
inside a single CUDA graph.

Design choices:
- Forward-only (no reverse-mode episode tape or checkpoint storage; all kernels
  ``enable_backward=False``).
- Uses one ``CapturedSort`` + one ``InclusiveIntScan`` across all ``B`` lanes
  via segmented sort keys ``b * (grid_nodes + 1) + flat_node_id``.
- Uses the exact analytic cached particle linearization and 2x2/3x3 nodal block
  preconditioner from ``linearization.py``, paired with ``BatchedAdaptiveGMRES``
  and ``batched_iteration_kernels``.
- Persistent ``settling`` and ``step`` CUDA graphs reused across heterogeneous
  ``reset()`` calls via in-place per-lane model array updates.
"""

import math
from functools import lru_cache
from types import SimpleNamespace
from typing import Sequence

import numpy as np
import warp as wp

from ...contracts.metrics import (
    LEDGER_DISSIPATED,
    LEDGER_TIME,
    LEDGER_WIDTH,
    LEDGER_WORK_POSITIVE,
    LEDGER_WORK_SIGNED,
    NEWTON_COUNT_WIDTH,
    WORK_INCREMENT_WIDTH,
)
from ...contracts.status_codes import BINARY_STATE_FAILED, BINARY_STATE_OK, ROOT_OK
from ..numerics.policy import (
    LINEAR_ACCEPTANCE_EPS_FACTOR,
    LINEAR_ACCEPTANCE_RTOL_FACTOR,
)
from ._solver_limits import mpm_support_capacity
from ._terrain import populate_terrain
from .batched_gmres import BatchedAdaptiveGMRES
from .batched_iteration import batched_iteration_kernels
from .config import MPMConfig
from .host_types import FieldArrays, HostArray
from .kernels import kernels as mpm_kernels
from .local import functions
from .model import Bundle
from .scan import InclusiveIntScan
from .support import CapturedSort
from .work import positive_work_function


_BATCHED_MPM_FIELDS = (
    "reference",
    "volume",
    "alpha",
    "young",
    "poisson",
    "density",
    "strength",
    "direction",
    "kind",
    "channel",
    "contact_area",
)
_SHARED_MPM_FIELDS = ("face_offset",)
_INT_FIELDS = frozenset(("kind", "channel"))
_VEC_FIELDS = frozenset(("reference", "direction", "face_offset"))


@lru_cache(maxsize=4)
def batched_mpm_kernels(dim: "int", precision: "str") -> "SimpleNamespace":
    """Return cached batched MPM kernels with leading batch dimension B."""
    base = mpm_kernels(dim, precision)
    local = functions(dim, precision)
    positive_work = positive_work_function(precision)
    real, vec, mat, ivec = base.real, base.vec, base.mat, base.ivec
    Parameters, Terrain = base.Parameters, base.Model
    D = dim
    S = 3**dim
    FACES = 2 * dim
    eye = wp.constant(mat(*[float(i == j) for i in range(dim) for j in range(dim)]))
    module = f"envs.soft_walker.engine.warp_native.batched_mpm_d{dim}_{precision}_v2"

    def struct(cls: "type") -> "wp.codegen.Struct":
        return wp.struct(cls, module=module)

    @struct
    class BatchedModel:
        reference: wp.array2d(dtype=vec)
        volume: wp.array2d(dtype=real)
        alpha: wp.array2d(dtype=real)
        young: wp.array2d(dtype=real)
        poisson: wp.array2d(dtype=real)
        density: wp.array2d(dtype=real)
        strength: wp.array2d(dtype=real)
        direction: wp.array2d(dtype=vec)
        kind: wp.array2d(dtype=int)
        channel: wp.array2d(dtype=int)
        face_offset: wp.array(dtype=vec)
        contact_area: wp.array3d(dtype=real)
        terrain: Terrain

    @struct
    class BatchedState:
        x: wp.array2d(dtype=vec)
        v: wp.array2d(dtype=vec)
        F: wp.array2d(dtype=mat)
        C: wp.array2d(dtype=mat)
        actuator: wp.array2d(dtype=real)
        ledger: wp.array2d(dtype=real)
        status: wp.array(dtype=int)

    @struct
    class BatchedSupport:
        ids: wp.array3d(dtype=int)
        weight: wp.array3d(dtype=real)
        gradient: wp.array3d(dtype=vec)
        offset: wp.array3d(dtype=vec)
        valid: wp.array2d(dtype=int)
        mass: wp.array2d(dtype=real)
        momentum: wp.array2d(dtype=vec)
        predictor: wp.array2d(dtype=vec)
        scale: wp.array2d(dtype=real)
        diagonal: wp.array2d(dtype=real)
        totals: wp.array2d(dtype=real)
        live: wp.array(dtype=int)

    @struct
    class BatchedCache:
        inverse_active: wp.array2d(dtype=mat)
        inverse_transpose: wp.array2d(dtype=mat)
        active_stress: wp.array2d(dtype=mat)
        mu: wp.array2d(dtype=real)
        lam: wp.array2d(dtype=real)
        coefficient: wp.array2d(dtype=real)
        marker_jacobian: wp.array3d(dtype=mat)

    @wp.func(module=module)
    def gather(b: int, p: int, st: BatchedSupport, cfg: Parameters, q: wp.array2d(dtype=vec)):
        velocity = vec()
        gradient = mat()
        affine = mat()
        for slot in range(S):
            row = st.ids[b, p, slot]
            factor = cfg.velocity_ref / st.scale[b, row]
            gv = q[b, row] * factor
            velocity = velocity + st.weight[b, p, slot] * gv
            gradient = gradient + wp.outer(gv, st.gradient[b, p, slot])
            affine = affine + st.weight[b, p, slot] * wp.outer(gv, st.offset[b, p, slot])
        return velocity, gradient, real(4) / (cfg.h * cfg.h) * affine

    @wp.func(module=module)
    def material_amount(
        b: int, p: int, model: BatchedModel, next_a: wp.array2d(dtype=real), cfg: Parameters
    ):
        command = model.strength[b, p] * next_a[b, model.channel[b, p]]
        strain = cfg.log_stretch * command
        active_stress = real(0)
        if cfg.stress_mode != 0:
            strain = real(0)
            active_stress = (
                cfg.stress_ratio
                * model.young[b, p]
                / (real(2) * (real(1) + model.poisson[b, p]))
                * command
            )
        return strain, active_stress

    # --- Compact support build across all B lanes ---

    @wp.kernel(module=module, enable_backward=False)
    def build_stencil(
        model: BatchedModel,
        state: BatchedState,
        cfg: Parameters,
        st: BatchedSupport,
        active: wp.array(dtype=int),
        grid_stride: int,
        keys: wp.array(dtype=int),
        order: wp.array(dtype=int),
    ):
        b, p = wp.tid()
        n_particles = model.alpha.shape[1]
        sentinel = b * grid_stride + (grid_stride - 1)
        if active[b] == 0:
            st.valid[b, p] = 1
            for slot in range(S):
                idx = (b * n_particles + p) * S + slot
                keys[idx] = sentinel
                order[idx] = idx
            return
        part_active = model.alpha[b, p] * model.density[b, p] * model.volume[b, p] > real(0)
        x = model.reference[b, p]
        if part_active:
            x = state.x[b, p]
        u = (x - cfg.origin) / cfg.h
        base_cell = ivec()
        f = vec()
        valid = int(1)
        for axis in range(D):
            base_cell[axis] = int(wp.floor(u[axis] - real(0.5)))
            f[axis] = u[axis] - real(base_cell[axis])
            if base_cell[axis] < 0 or base_cell[axis] + 2 >= cfg.shape[axis]:
                valid = 0
        st.valid[b, p] = valid if part_active else 1
        lane_key_base = b * grid_stride
        for slot in range(S):
            ch = base.choice(slot)
            weights = vec()
            deriv = vec()
            offset = vec()
            key = int(0)
            for axis in range(D):
                w, dw = base.basis(f[axis], ch[axis])
                weights[axis] = w
                deriv[axis] = dw / cfg.h
                node = base_cell[axis] + ch[axis]
                key = key * cfg.shape[axis] + wp.clamp(node, 0, cfg.shape[axis] - 1)
                offset[axis] = (real(node) - u[axis]) * cfg.h
            weight = real(1)
            for axis in range(D):
                weight = weight * weights[axis]
            gradient = vec()
            for axis in range(D):
                value = deriv[axis]
                for other in range(D):
                    if other != axis:
                        value = value * weights[other]
                gradient[axis] = value
            st.weight[b, p, slot] = weight
            st.gradient[b, p, slot] = gradient
            st.offset[b, p, slot] = offset
            idx = (b * n_particles + p) * S + slot
            keys[idx] = (lane_key_base + key) if part_active else sentinel
            order[idx] = idx

    @wp.kernel(module=module, enable_backward=False)
    def mark_unique(
        keys: wp.array(dtype=int),
        lane_slots: int,
        grid_stride: int,
        flags: wp.array(dtype=int),
    ):
        i = wp.tid()
        b = i // lane_slots
        local_i = i - b * lane_slots
        sentinel = b * grid_stride + (grid_stride - 1)
        is_new = keys[i] < sentinel
        if local_i > 0:
            is_new = is_new and keys[i] != keys[i - 1]
        flags[i] = int(is_new)

    @wp.kernel(module=module, enable_backward=False)
    def assign_rows(
        keys: wp.array(dtype=int),
        order: wp.array(dtype=int),
        prefix: wp.array(dtype=int),
        lane_slots: int,
        n_particles: int,
        grid_stride: int,
        st: BatchedSupport,
    ):
        i = wp.tid()
        b = i // lane_slots
        local_i = i - b * lane_slots
        base_prefix = int(0)
        if b > 0:
            base_prefix = prefix[b * lane_slots - 1]
        sentinel = b * grid_stride + (grid_stride - 1)
        row = int(0)
        if keys[i] < sentinel:
            row = (prefix[i] - base_prefix) - 1
        orig_local = order[i] - b * lane_slots
        p = orig_local // S
        slot = orig_local - p * S
        if row >= st.mass.shape[1]:
            wp.atomic_min(st.valid, b, p, 0)
            row = 0
        st.ids[b, p, slot] = row
        if local_i == lane_slots - 1:
            st.live[b] = wp.min(prefix[i] - base_prefix, st.mass.shape[1])

    @wp.kernel(module=module, enable_backward=False)
    def clear_grid_support(active: wp.array(dtype=int), st: BatchedSupport):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        st.mass[b, i] = real(0)
        st.momentum[b, i] = vec()
        st.diagonal[b, i] = real(0)
        if i == 0:
            st.totals[b, 0] = real(0)
            st.totals[b, 1] = real(0)

    @wp.kernel(module=module, enable_backward=False)
    def p2g(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        active: wp.array(dtype=int),
    ):
        b, p = wp.tid()
        if active[b] == 0:
            return
        mass = model.alpha[b, p] * model.volume[b, p] * model.density[b, p]
        if mass > real(0):
            for slot in range(S):
                row = st.ids[b, p, slot]
                weighted_mass = mass * st.weight[b, p, slot]
                velocity = state.v[b, p] + state.C[b, p] * st.offset[b, p, slot]
                wp.atomic_add(st.mass, b, row, weighted_mass)
                wp.atomic_add(st.momentum, b, row, weighted_mass * velocity)

    @wp.kernel(module=module, enable_backward=False)
    def mass_totals(st: BatchedSupport, active: wp.array(dtype=int)):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        if st.mass[b, i] > real(0):
            wp.atomic_add(st.totals, b, 0, st.mass[b, i])
            wp.atomic_add(st.totals, b, 1, real(1))

    @wp.kernel(module=module, enable_backward=False)
    def prepare_grid(
        st: BatchedSupport,
        cfg: Parameters,
        active: wp.array(dtype=int),
        guess: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        predictor = vec()
        scale = real(1)
        if st.mass[b, i] > real(0):
            predictor = st.momentum[b, i] / st.mass[b, i]
            if cfg.weighted != 0:
                average = st.totals[b, 0] / wp.max(st.totals[b, 1], real(1))
                scale = wp.sqrt(st.mass[b, i] / wp.max(average, real(1.0e-30)))
        st.predictor[b, i] = predictor
        st.scale[b, i] = scale
        guess[b, i] = predictor * scale / cfg.velocity_ref

    @wp.kernel(module=module, enable_backward=False)
    def actuator(
        state: BatchedState,
        command: wp.array2d(dtype=real),
        cfg: Parameters,
        active: wp.array(dtype=int),
        next_a: wp.array2d(dtype=real),
    ):
        b, c = wp.tid()
        if active[b] == 0:
            return
        value = command[b, c]
        if cfg.tau > real(0):
            value = command[b, c] + (state.actuator[b, c] - command[b, c]) * wp.exp(-cfg.dt / cfg.tau)
        next_a[b, c] = value

    @wp.kernel(module=module, enable_backward=False)
    def bound_diagonal(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        next_a: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0):
            return
        young, nu = model.young[b, p], model.poisson[b, p]
        mu = young / (real(2) * (real(1) + nu))
        lam = young * nu / ((real(1) + nu) * (real(1) - real(2) * nu))
        amount, sigma = material_amount(b, p, model, next_a, cfg)
        modulus = lam + real(2) * mu + wp.abs(sigma)
        for slot in range(S):
            g = st.gradient[b, p, slot]
            value = model.alpha[b, p] * model.volume[b, p] * modulus * wp.dot(g, g)
            if cfg.contact != 0:
                for face in range(FACES):
                    r = state.F[b, p] * model.face_offset[face]
                    h = st.weight[b, p, slot] + wp.dot(g, r)
                    value = value + cfg.stiffness * model.contact_area[b, p, face] * h * h
            wp.atomic_add(st.diagonal, b, st.ids[b, p, slot], value)

    @wp.kernel(module=module, enable_backward=False)
    def finalize_diagonal(st: BatchedSupport, cfg: Parameters, active: wp.array(dtype=int)):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        value = real(1)
        if st.mass[b, i] > real(0):
            value = real(1) + cfg.dt * cfg.dt * st.diagonal[b, i] / st.mass[b, i]
        st.diagonal[b, i] = value

    # --- Primal force & residual ---

    @wp.kernel(module=module, enable_backward=False)
    def zero_vec(active: wp.array(dtype=int), out: wp.array2d(dtype=vec)):
        b, i = wp.tid()
        if active[b] == 0:
            return
        out[b, i] = vec()

    @wp.kernel(module=module, enable_backward=False)
    def zero_mat(st: BatchedSupport, active: wp.array(dtype=int), out: wp.array2d(dtype=mat)):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        out[b, i] = mat()

    @wp.kernel(module=module, enable_backward=False)
    def force(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        q: wp.array2d(dtype=vec),
        next_a: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        output: wp.array2d(dtype=vec),
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0):
            return
        velocity, gradient, affine = gather(b, p, st, cfg, q)
        increment = cfg.dt * gradient * state.F[b, p]
        delta = state.F[b, p] - eye + increment
        amount, sigma = material_amount(b, p, model, next_a, cfg)
        P = local.stress(
            delta,
            model.young[b, p],
            model.poisson[b, p],
            amount,
            model.direction[b, p],
            model.kind[b, p],
        )
        act_proj = sigma * local.projector(model.direction[b, p], model.kind[b, p])
        P = P + act_proj + delta * act_proj
        weighted_stress = -model.alpha[b, p] * model.volume[b, p] * P * wp.transpose(state.F[b, p])
        contact_force = vec()
        contact_moment = mat()
        if cfg.contact != 0:
            for face in range(FACES):
                area = model.contact_area[b, p, face]
                if area > real(0):
                    r = state.F[b, p] * model.face_offset[face]
                    marker_v = velocity + gradient * r
                    marker_x = state.x[b, p] + r + cfg.dt * marker_v
                    cf, diss = base.contact(marker_x, marker_v, area, model.terrain, cfg)
                    contact_force = contact_force + cf
                    contact_moment = contact_moment + wp.outer(cf, r)
        for slot in range(S):
            contribution = (weighted_stress + contact_moment) * st.gradient[b, p, slot] + st.weight[
                b, p, slot
            ] * contact_force
            wp.atomic_add(output, b, st.ids[b, p, slot], contribution)

    @wp.kernel(module=module, enable_backward=False)
    def residual_grid(
        st: BatchedSupport,
        cfg: Parameters,
        q: wp.array2d(dtype=vec),
        forces: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        residual: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        fi = forces[b, i]
        forces[b, i] = vec()
        result = q[b, i]
        if st.mass[b, i] > real(0):
            gravity = vec()
            gravity[cfg.axis] = -cfg.gravity
            velocity = q[b, i] * cfg.velocity_ref / st.scale[b, i]
            result = (
                (velocity - st.predictor[b, i] - cfg.dt * (fi / st.mass[b, i] + gravity))
                * st.scale[b, i]
                / cfg.velocity_ref
            )
        residual[b, i] = result

    # --- Cached analytic linearization & 2x2/3x3 nodal block preconditioner ---

    @wp.kernel(module=module, enable_backward=False)
    def build_cache(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        q: wp.array2d(dtype=vec),
        next_a: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        cache: BatchedCache,
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0):
            return
        velocity, gradient, affine = gather(b, p, st, cfg, q)
        delta = state.F[b, p] - eye + cfg.dt * gradient * state.F[b, p]
        amount, sigma = material_amount(b, p, model, next_a, cfg)
        A = local.inverse_active(amount, model.direction[b, p], model.kind[b, p])
        elastic = local.elastic_delta(delta, amount, model.direction[b, p], model.kind[b, p])
        dv, nonlinear = local.volume_delta(elastic)
        mu = model.young[b, p] / (real(2) * (real(1) + model.poisson[b, p]))
        lam = (
            model.young[b, p]
            * model.poisson[b, p]
            / ((real(1) + model.poisson[b, p]) * (real(1) - real(2) * model.poisson[b, p]))
        )
        cache.inverse_active[b, p] = A
        cache.inverse_transpose[b, p] = wp.transpose(wp.inverse(eye + elastic))
        cache.active_stress[b, p] = sigma * local.projector(model.direction[b, p], model.kind[b, p])
        cache.mu[b, p] = mu
        cache.lam[b, p] = lam
        cache.coefficient[b, p] = lam * local.log1p(dv) - mu
        for face in range(FACES):
            jacobian = mat()
            area = model.contact_area[b, p, face]
            if cfg.contact != 0 and area > real(0):
                r = state.F[b, p] * model.face_offset[face]
                marker_v = velocity + gradient * r
                marker_x = state.x[b, p] + r + cfg.dt * marker_v
                for axis in range(D):
                    direction = vec()
                    direction[axis] = real(1)
                    column = base.contact_tangent(
                        marker_x, marker_v, cfg.dt * direction, direction, area, model.terrain, cfg
                    )
                    for row in range(D):
                        jacobian[row, axis] = column[row]
            cache.marker_jacobian[b, p, face] = jacobian

    @wp.kernel(module=module, enable_backward=False)
    def apply_cache(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        direction: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        cache: BatchedCache,
        output: wp.array2d(dtype=vec),
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0):
            return
        dv, gradient, affine = gather(b, p, st, cfg, direction)
        increment = cfg.dt * gradient * state.F[b, p]
        A = cache.inverse_active[b, p]
        G = cache.inverse_transpose[b, p]
        H = increment * A
        dP = (
            cache.mu[b, p] * H
            + cache.lam[b, p] * wp.ddot(G, H) * G
            - cache.coefficient[b, p] * G * wp.transpose(H) * G
        ) * wp.transpose(A)
        dP = dP + increment * cache.active_stress[b, p]
        weighted = -model.alpha[b, p] * model.volume[b, p] * dP * wp.transpose(state.F[b, p])
        contact_force = vec()
        contact_moment = mat()
        if cfg.contact != 0:
            for face in range(FACES):
                if model.contact_area[b, p, face] > real(0):
                    r = state.F[b, p] * model.face_offset[face]
                    marker_dv = dv + gradient * r
                    change = cache.marker_jacobian[b, p, face] * marker_dv
                    contact_force = contact_force + change
                    contact_moment = contact_moment + wp.outer(change, r)
        for slot in range(S):
            contribution = (weighted + contact_moment) * st.gradient[b, p, slot] + st.weight[
                b, p, slot
            ] * contact_force
            wp.atomic_add(output, b, st.ids[b, p, slot], contribution)

    @wp.kernel(module=module, enable_backward=False)
    def tangent_grid(
        st: BatchedSupport,
        cfg: Parameters,
        x: wp.array2d(dtype=vec),
        force_derivative: wp.array2d(dtype=vec),
        y: wp.array2d(dtype=vec),
        alpha: real,
        beta: real,
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= st.live[b]:
            return
        fdi = force_derivative[b, i]
        force_derivative[b, i] = vec()
        value = x[b, i]
        if st.mass[b, i] > real(0):
            factor = st.scale[b, i] / (st.mass[b, i] * cfg.velocity_ref)
            value = value - cfg.dt * fdi * factor
        old = vec()
        if beta != real(0):
            old = beta * y[b, i]
        out[b, i] = alpha * value + old

    @wp.kernel(module=module, enable_backward=False)
    def diagonal_blocks(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        cache: BatchedCache,
        active: wp.array(dtype=int),
        blocks: wp.array2d(dtype=mat),
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0) or st.valid[b, p] == 0:
            return
        F = state.F[b, p]
        FT = wp.transpose(F)
        A = cache.inverse_active[b, p]
        AT = wp.transpose(A)
        G = cache.inverse_transpose[b, p]
        act_stress = cache.active_stress[b, p]
        mu = cache.mu[b, p]
        lam_minus_coeff = cache.lam[b, p] - cache.coefficient[b, p]
        prefactor = -model.alpha[b, p] * model.volume[b, p] * cfg.dt
        for slot in range(S):
            row = st.ids[b, p, slot]
            gradient = st.gradient[b, p, slot]
            gf = FT * gradient
            a = AT * gf
            ga = G * a
            iso = mu * wp.dot(a, a) + wp.dot(gf, act_stress * gf)
            block = prefactor * (iso * eye + lam_minus_coeff * wp.outer(ga, ga))
            if cfg.contact != 0:
                wt = st.weight[b, p, slot]
                for face in range(FACES):
                    if model.contact_area[b, p, face] > real(0):
                        r = F * model.face_offset[face]
                        w = wt + wp.dot(gradient, r)
                        block = block + (w * w) * cache.marker_jacobian[b, p, face]
            wp.atomic_add(blocks, b, row, block)

    @wp.kernel(module=module, enable_backward=False)
    def invert_blocks(
        st: BatchedSupport,
        cfg: Parameters,
        blocks: wp.array2d(dtype=mat),
        active: wp.array(dtype=int),
        threshold: real,
        inverse: wp.array2d(dtype=mat),
    ):
        b, row = wp.tid()
        if active[b] == 0 or row >= st.live[b]:
            return
        B_mat = eye
        if st.mass[b, row] > real(0):
            B_mat = eye - cfg.dt / st.mass[b, row] * blocks[b, row]
        scale = wp.sqrt(wp.ddot(B_mat, B_mat))
        safe = wp.isfinite(scale) and scale > real(0)
        normal = eye
        if safe:
            normal = B_mat / scale
            determinant = wp.determinant(normal)
            safe = wp.isfinite(determinant) and wp.abs(determinant) > threshold
        result = eye / st.diagonal[b, row]
        if safe:
            result = wp.inverse(normal) / scale
        inverse[b, row] = result

    @wp.kernel(module=module, enable_backward=False)
    def apply_block_precond(
        st: BatchedSupport,
        blocks: wp.array2d(dtype=mat),
        x: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        out: wp.array2d(dtype=vec),
    ):
        b, row = wp.tid()
        if active[b] == 0 or row >= st.live[b]:
            return
        out[b, row] = blocks[b, row] * x[b, row]

    # --- Validity, commit, state management, obs packing ---

    @wp.kernel(module=module, enable_backward=False)
    def valid_state(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        q: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        bad: wp.array(dtype=int),
    ):
        b, p = wp.tid()
        if active[b] == 0 or model.alpha[b, p] <= real(0):
            return
        velocity, gradient, affine = gather(b, p, st, cfg, q)
        determinant = wp.determinant(eye + (state.F[b, p] - eye) + cfg.dt * gradient * state.F[b, p])
        valid = (
            wp.isfinite(determinant)
            and determinant > cfg.min_J
            and st.valid[b, p] != 0
            and base.support_valid(state.x[b, p] + cfg.dt * velocity, cfg) != 0
        )
        if not valid:
            wp.atomic_max(bad, b, 1)

    @wp.kernel(module=module, enable_backward=False)
    def commit(
        model: BatchedModel,
        state: BatchedState,
        st: BatchedSupport,
        cfg: Parameters,
        q: wp.array2d(dtype=vec),
        next_a: wp.array2d(dtype=real),
        code: wp.array(dtype=int),
        active: wp.array(dtype=int),
        out: BatchedState,
        work: wp.array2d(dtype=real),
        accumulate_travel: int,
        travel_x: wp.array(dtype=real),
    ):
        b, p = wp.tid()
        if active[b] == 0:
            return
        if code[b] == ROOT_OK and state.status[b] == BINARY_STATE_OK and model.alpha[b, p] > real(0):
            velocity, gradient, affine = gather(b, p, st, cfg, q)
            increment = cfg.dt * gradient * state.F[b, p]
            delta = state.F[b, p] - eye + increment
            out.x[b, p] = state.x[b, p] + cfg.dt * velocity
            out.v[b, p] = velocity
            out.F[b, p] = eye + delta
            out.C[b, p] = affine
            if accumulate_travel != 0:
                pmass = model.alpha[b, p] * model.volume[b, p] * model.density[b, p]
                wp.atomic_add(travel_x, b, pmass * cfg.dt * velocity[0])
            amount, sigma = material_amount(b, p, model, next_a, cfg)
            w = real(0)
            if cfg.stress_mode != 0:
                act_proj = sigma * local.projector(model.direction[b, p], model.kind[b, p])
                w = -wp.ddot(act_proj + delta * act_proj, increment)
            else:
                previous = cfg.log_stretch * model.strength[b, p] * state.actuator[b, model.channel[b, p]]
                w = local.strain_work(
                    delta,
                    model.young[b, p],
                    model.poisson[b, p],
                    previous,
                    amount,
                    model.direction[b, p],
                    model.kind[b, p],
                )
            w = w * model.alpha[b, p] * model.volume[b, p]
            dissipation = real(0)
            if cfg.contact != 0:
                for face in range(FACES):
                    area = model.contact_area[b, p, face]
                    if area > real(0):
                        r = state.F[b, p] * model.face_offset[face]
                        marker_v = velocity + gradient * r
                        cf, power = base.contact(
                            state.x[b, p] + r + cfg.dt * marker_v,
                            marker_v,
                            area,
                            model.terrain,
                            cfg,
                        )
                        dissipation = dissipation + power
            wp.atomic_add(work, b, LEDGER_WORK_SIGNED, w)
            wp.atomic_add(work, b, LEDGER_WORK_POSITIVE, positive_work(w))
            wp.atomic_add(work, b, LEDGER_DISSIPATED, cfg.dt * dissipation)
        else:
            out.x[b, p] = state.x[b, p]
            out.v[b, p] = state.v[b, p]
            out.F[b, p] = state.F[b, p]
            out.C[b, p] = state.C[b, p]

    @wp.kernel(module=module, enable_backward=False)
    def finish_state(
        state: BatchedState,
        next_a: wp.array2d(dtype=real),
        cfg: Parameters,
        code: wp.array(dtype=int),
        work: wp.array2d(dtype=real),
        active: wp.array(dtype=int),
        out: BatchedState,
    ):
        b = wp.tid()
        if active[b] == 0:
            return
        if code[b] == ROOT_OK and state.status[b] == BINARY_STATE_OK:
            out.status[b] = BINARY_STATE_OK
            for i in range(WORK_INCREMENT_WIDTH):
                out.ledger[b, i] = state.ledger[b, i] + work[b, i]
            out.ledger[b, LEDGER_TIME] = state.ledger[b, LEDGER_TIME] + cfg.dt
            for c in range(next_a.shape[1]):
                out.actuator[b, c] = next_a[b, c]
        else:
            out.status[b] = BINARY_STATE_FAILED
            for i in range(LEDGER_WIDTH):
                out.ledger[b, i] = state.ledger[b, i]
            for c in range(next_a.shape[1]):
                out.actuator[b, c] = state.actuator[b, c]
            active[b] = 0

    @wp.kernel(module=module, enable_backward=False)
    def copy_state_masked(src: BatchedState, dst: BatchedState, mask: wp.array(dtype=int)):
        b, i = wp.tid()
        if mask[b] == 0:
            return
        if i < src.x.shape[1]:
            dst.x[b, i] = src.x[b, i]
            dst.v[b, i] = src.v[b, i]
            dst.F[b, i] = src.F[b, i]
            dst.C[b, i] = src.C[b, i]
        if i < src.actuator.shape[1]:
            dst.actuator[b, i] = src.actuator[b, i]
        if i < LEDGER_WIDTH:
            dst.ledger[b, i] = src.ledger[b, i]
        if i == 0:
            dst.status[b] = src.status[b]

    @wp.kernel(module=module, enable_backward=False)
    def reset_state_masked(
        model: BatchedModel, dst: BatchedState, mask: wp.array(dtype=int)
    ):
        b, i = wp.tid()
        if mask[b] == 0:
            return
        if i < dst.x.shape[1]:
            dst.x[b, i] = model.reference[b, i]
            dst.v[b, i] = vec()
            dst.F[b, i] = eye
            dst.C[b, i] = mat()
        if i < dst.actuator.shape[1]:
            dst.actuator[b, i] = real(0)
        if i < LEDGER_WIDTH:
            dst.ledger[b, i] = real(0)
        if i == 0:
            dst.status[b] = BINARY_STATE_OK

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
        model: BatchedModel,
        s: BatchedState,
        action_mask: wp.array2d(dtype=real),
        obs: wp.array2d(dtype=real),
    ):
        b, i = wp.tid()
        n_p = s.x.shape[1]
        n_ch = s.actuator.shape[1]
        n_act = action_mask.shape[1]
        off_v = n_p * D
        off_F = off_v + n_p * D
        off_C = off_F + n_p * D * D
        off_a = off_C + n_p * D * D
        off_l = off_a + n_ch
        off_m = off_l + LEDGER_WIDTH
        if i < n_p:
            dx = s.x[b, i] - model.reference[b, i]
            v = s.v[b, i]
            F = s.F[b, i]
            C_mat = s.C[b, i]
            for d in range(D):
                obs[b, i * D + d] = dx[d]
                obs[b, off_v + i * D + d] = v[d]
                for d2 in range(D):
                    obs[b, off_F + (i * D + d) * D + d2] = F[d, d2]
                    obs[b, off_C + (i * D + d) * D + d2] = C_mat[d, d2]
        if i < n_ch:
            obs[b, off_a + i] = s.actuator[b, i]
        if i < LEDGER_WIDTH:
            obs[b, off_l + i] = s.ledger[b, i]
        if i < n_act:
            obs[b, off_m + i] = action_mask[b, i]

    return SimpleNamespace(**locals())


class BatchedMPMSolver:
    """True batched multi-env GPU/CPU solver for MPM2D and MPM3D."""

    def __init__(
        self,
        template: Bundle,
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
        self.config: MPMConfig = template.config
        self.dim = self.config.dim
        self.precision = str(template.fields["reference"].dtype)
        self.dtype = np.dtype(self.precision)
        self.substeps = int(substeps)
        self.settling_steps = int(settling_steps)

        self.k = k = batched_mpm_kernels(self.dim, self.precision)
        self.it = batched_iteration_kernels(self.dim, self.precision)
        self.n = len(template.fields["reference"])
        self.channels = int(template.channels)
        _, raw_cap = mpm_support_capacity(
            self.n, self.config.grid_shape, self.config.compact_nodes
        )
        if self.dim == 3 and self.config.compact_nodes == 0:
            self.capacity = min(raw_cap, 2048)
        else:
            self.capacity = raw_cap
        self.grid_nodes = math.prod(self.config.grid_shape)
        self.grid_stride = self.grid_nodes + 1
        self.lane_slots = self.n * k.S
        self.total_slots = self.num_envs * self.lane_slots
        if self.num_envs * self.grid_stride >= 2**31 - 1:
            raise ValueError("Batched MPM segmented sort keys exceed int32 capacity")

        B, n, cap, D = self.num_envs, self.n, self.capacity, self.dim

        p = self.parameters = k.Parameters()
        cfg = self.config
        p.shape, p.origin = k.ivec(*cfg.grid_shape), k.vec(*cfg.origin)
        p.h, p.dt, p.gravity, p.axis = cfg.spacing, cfg.dt, cfg.gravity, cfg.vertical_axis
        p.velocity_ref, p.tau = cfg.velocity_ref, cfg.actuator_tau
        p.log_stretch, p.stress_ratio = cfg.max_log_stretch, cfg.active_stress_ratio
        p.stress_mode, p.weighted = int(cfg.actuation_model == "active_stress"), int(cfg.mass_weighted)
        p.min_J, p.contact, p.stiffness = cfg.min_J, int(cfg.contact_enabled), cfg.contact_stiffness
        p.width, p.friction, p.velocity_width = cfg.contact_width, cfg.friction, cfg.friction_width
        p.atol = cfg.atol64 if self.precision == "float64" else cfg.atol32
        rt = cfg.linear_rtol64 if self.precision == "float64" else cfg.linear_rtol32
        p.linear_limit = (
            LINEAR_ACCEPTANCE_RTOL_FACTOR * rt
            + LINEAR_ACCEPTANCE_EPS_FACTOR * np.finfo(self.precision).eps
        )
        p.max_newton, p.max_backtracks, p.armijo = cfg.max_newton, cfg.max_backtracks, cfg.armijo

        # Allocate BatchedModel
        self.model = k.BatchedModel()
        for name, value in template.fields.items():
            wp_dtype = self._field_dtype(name)
            arr = np.asarray(value)
            if name in _SHARED_MPM_FIELDS:
                setattr(self.model, name, wp.array(arr, dtype=wp_dtype, device=self.device))
            else:
                batched = np.broadcast_to(arr[None, ...], (B,) + arr.shape).copy()
                setattr(self.model, name, wp.array(batched, dtype=wp_dtype, device=self.device))
        terrain = k.Terrain()
        populate_terrain(terrain, template.terrain, cfg, k.base, self.device)
        self.model.terrain = terrain

        # States
        self.working = self._alloc_state()
        self.output = self._alloc_state()
        self.saved_reset = self._alloc_state()
        self.launch_state_size = max(n, self.channels, LEDGER_WIDTH)

        # Compact support + segmented sort & scan
        st = self.st = k.BatchedSupport()
        st.ids = wp.zeros((B, n, k.S), dtype=int, device=self.device)
        st.weight = wp.zeros((B, n, k.S), dtype=k.real, device=self.device)
        st.gradient = wp.zeros((B, n, k.S), dtype=k.vec, device=self.device)
        st.offset = wp.zeros((B, n, k.S), dtype=k.vec, device=self.device)
        st.valid = wp.ones((B, n), dtype=int, device=self.device)
        st.mass = wp.zeros((B, cap), dtype=k.real, device=self.device)
        st.momentum = wp.zeros((B, cap), dtype=k.vec, device=self.device)
        st.predictor = wp.zeros((B, cap), dtype=k.vec, device=self.device)
        st.scale = wp.ones((B, cap), dtype=k.real, device=self.device)
        st.diagonal = wp.ones((B, cap), dtype=k.real, device=self.device)
        st.totals = wp.zeros((B, 2), dtype=k.real, device=self.device)
        st.live = wp.zeros(B, dtype=int, device=self.device)

        self.keys = wp.zeros(2 * self.total_slots, dtype=int, device=self.device)
        self.order = wp.zeros(2 * self.total_slots, dtype=int, device=self.device)
        self.flags = wp.zeros(self.total_slots, dtype=int, device=self.device)
        self.prefix = wp.zeros(self.total_slots, dtype=int, device=self.device)
        self.sort = CapturedSort(self.keys, self.order, self.total_slots)
        self.scan = InclusiveIntScan(self.total_slots, self.device)

        # Cached analytic linearization & nodal block preconditioner
        cache = self.cache = k.BatchedCache()
        cache.inverse_active = wp.zeros((B, n), dtype=k.mat, device=self.device)
        cache.inverse_transpose = wp.zeros((B, n), dtype=k.mat, device=self.device)
        cache.active_stress = wp.zeros((B, n), dtype=k.mat, device=self.device)
        cache.mu = wp.zeros((B, n), dtype=k.real, device=self.device)
        cache.lam = wp.zeros((B, n), dtype=k.real, device=self.device)
        cache.coefficient = wp.zeros((B, n), dtype=k.real, device=self.device)
        cache.marker_jacobian = wp.zeros((B, n, k.FACES), dtype=k.mat, device=self.device)
        self.diag_blocks = wp.zeros((B, cap), dtype=k.mat, device=self.device)
        self.inv_blocks = wp.zeros((B, cap), dtype=k.mat, device=self.device)

        # Solver workspaces on compact grid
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
        ):
            setattr(self, name, wp.zeros((B, cap), dtype=k.vec, device=self.device))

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

        self.gmres = BatchedAdaptiveGMRES(
            B,
            cap,
            k.vec,
            self.device,
            restart=cfg.restart,
            tol=rt,
            atol=0.0,
            maxiter=cfg.restart * cfg.max_restarts,
            live_counts=self.st.live,
            reduce_block=256 if self.dim == 2 else 512,
        )

        # Packed observations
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
        raw_obs = n * (2 * D + 2 * D * D) + self.channels + LEDGER_WIDTH + mask_arr.shape[1]
        self.obs_size = raw_obs if observation_size is None else int(observation_size)
        self.obs_buf = wp.zeros((B, self.obs_size), dtype=k.real, device=self.device)
        self.obs_launch_n = max(n, self.channels, LEDGER_WIDTH, mask_arr.shape[1])

        base_m = float(
            np.sum(template.fields["alpha"] * template.fields["volume"] * template.fields["density"])
        )
        self.mass_sum = np.full(B, base_m, dtype=np.float64)

        self._step_graph = None
        self._settle_graph = None

    def _field_dtype(self, name: str):
        k = self.k
        if name in _INT_FIELDS:
            return int
        if name in _VEC_FIELDS:
            return k.vec
        return k.real

    def _alloc_state(self):
        k, B, n = self.k, self.num_envs, self.n
        s = k.BatchedState()
        s.x = wp.zeros((B, n), dtype=k.vec, device=self.device)
        s.v = wp.zeros((B, n), dtype=k.vec, device=self.device)
        s.F = wp.zeros((B, n), dtype=k.mat, device=self.device)
        s.C = wp.zeros((B, n), dtype=k.mat, device=self.device)
        s.actuator = wp.zeros((B, self.channels), dtype=k.real, device=self.device)
        s.ledger = wp.zeros((B, LEDGER_WIDTH), dtype=k.real, device=self.device)
        s.status = wp.zeros(B, dtype=int, device=self.device)
        return s

    def _launch(self, kernel: wp.Kernel, dim, *args) -> None:
        wp.launch(kernel, dim=dim, inputs=list(args), device=self.device, record_tape=False)

    # --- One batched backward-Euler MPM substep ---

    def _prepare(self, command_arr: wp.array) -> None:
        B, n, cap, k = self.num_envs, self.n, self.capacity, self.k
        self._launch(
            k.build_stencil,
            (B, n),
            self.model,
            self.working,
            self.parameters,
            self.st,
            self.lane_active,
            self.grid_stride,
            self.keys,
            self.order,
        )
        self.sort()
        self._launch(k.mark_unique, self.total_slots, self.keys, self.lane_slots, self.grid_stride, self.flags)
        self.scan(self.flags, self.prefix)
        self._launch(
            k.assign_rows,
            self.total_slots,
            self.keys,
            self.order,
            self.prefix,
            self.lane_slots,
            n,
            self.grid_stride,
            self.st,
        )
        self._launch(k.clear_grid_support, (B, cap), self.lane_active, self.st)
        self._launch(k.p2g, (B, n), self.model, self.working, self.st, self.lane_active)
        self._launch(k.mass_totals, (B, cap), self.st, self.lane_active)
        self._launch(k.prepare_grid, (B, cap), self.st, self.parameters, self.lane_active, self.guess)
        self._launch(
            k.actuator, (B, self.channels), self.working, command_arr, self.parameters, self.lane_active, self.next_a
        )
        self._launch(
            k.bound_diagonal, (B, n), self.model, self.working, self.st, self.parameters, self.next_a, self.lane_active
        )
        self._launch(k.finalize_diagonal, (B, cap), self.st, self.parameters, self.lane_active)

    def _evaluate(self, q: wp.array, out: wp.array, active: wp.array) -> None:
        B, n, cap, k = self.num_envs, self.n, self.capacity, self.k
        self._launch(
            k.force, (B, n), self.model, self.working, self.st, self.parameters, q, self.next_a, active, self.force_buffer
        )
        self._launch(k.residual_grid, (B, cap), self.st, self.parameters, q, self.force_buffer, active, out)

    def _validity(self, q: wp.array, active: wp.array) -> None:
        self.bad.zero_()
        self._launch(
            self.k.valid_state,
            (self.num_envs, self.n),
            self.model,
            self.working,
            self.st,
            self.parameters,
            q,
            active,
            self.bad,
        )

    def _inspect(self, q: wp.array, r: wp.array, active: wp.array) -> None:
        self._validity(q, active)
        wp.launch(
            self.it.maximum,
            dim=(self.num_envs, 128),
            block_dim=128,
            inputs=[r, active, self.st.live, self.norm, self.bad],
            device=self.device,
            record_tape=False,
        )

    def _refresh_linearization(self, active: wp.array) -> None:
        B, n, cap, k = self.num_envs, self.n, self.capacity, self.k
        self._launch(
            k.build_cache,
            (B, n),
            self.model,
            self.working,
            self.st,
            self.parameters,
            self.q,
            self.next_a,
            active,
            self.cache,
        )
        self._launch(k.zero_mat, (B, cap), self.st, active, self.diag_blocks)
        self._launch(
            k.diagonal_blocks,
            (B, n),
            self.model,
            self.working,
            self.st,
            self.parameters,
            self.cache,
            active,
            self.diag_blocks,
        )
        self._launch(
            k.invert_blocks,
            (B, cap),
            self.st,
            self.parameters,
            self.diag_blocks,
            active,
            k.real(64 * np.finfo(self.precision).eps),
            self.inv_blocks,
        )

    def _matvec(self, x: wp.array, y: wp.array, z: wp.array, alpha: float, beta: float, active: wp.array) -> None:
        B, n, cap, k = self.num_envs, self.n, self.capacity, self.k
        self._launch(
            k.apply_cache,
            (B, n),
            self.model,
            self.working,
            self.st,
            self.parameters,
            x,
            active,
            self.cache,
            self.tangent_force,
        )
        self._launch(
            k.tangent_grid,
            (B, cap),
            self.st,
            self.parameters,
            x,
            self.tangent_force,
            y,
            k.real(alpha),
            k.real(beta),
            active,
            z,
        )

    def _precond(self, x: wp.array, out: wp.array, active: wp.array) -> None:
        self._launch(
            self.k.apply_block_precond,
            (self.num_envs, self.capacity),
            self.st,
            self.inv_blocks,
            x,
            active,
            out,
        )

    def _substep_body(self, command_arr: wp.array, accumulate_travel: int) -> None:
        B, n, cap, k, it = self.num_envs, self.n, self.capacity, self.k, self.it

        self._prepare(command_arr)
        wp.copy(self.q, self.guess)
        self._validity(self.q, self.lane_active)
        live = self.st.live
        self._launch(it.fallback, (B, cap), self.q, self.lane_active, live, self.bad)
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
            self._launch(it.candidate, (B, cap), self.q, self.delta, self.counts, self.line_cond, live, self.trial_q)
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
            self._launch(it.accept, (B, cap), self.trial_q, self.trial_r, self.accepted, live, self.q, self.residual)

        def newton_body() -> None:
            self._launch(it.negate, (B, cap), self.residual, self.newton_cond, live, self.rhs)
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
            k.commit,
            (B, n),
            self.model,
            self.working,
            self.st,
            self.parameters,
            self.q,
            self.next_a,
            self.code,
            self.lane_active,
            self.output,
            self.work,
            accumulate_travel,
            self.travel_x,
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
            self.model,
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )

    def _compile_graphs(self) -> None:
        if not self.device.is_cuda:
            return
        for mod in (self.k.module, self.it.module, self.gmres.k.module, "envs.soft_walker.engine.warp_native.scan"):
            wp.load_module(module=wp.get_module(mod), device=self.device)
        if self._step_graph is None:
            with wp.ScopedCapture(device=self.device) as cap:
                self._run_loop_program(self.substeps, self.command, 1)
            self._step_graph = cap.graph
        if self._settle_graph is None and self.settling_steps > 0:
            with wp.ScopedCapture(device=self.device) as cap:
                self._run_loop_program(self.settling_steps, self.zero_command, 0)
            self._settle_graph = cap.graph

    # --- Public batched API (identical interface to BatchedSolidSolver) ---

    def upload_designs(self, indices: Sequence[int], field_list: Sequence[FieldArrays]) -> None:
        if not indices:
            return
        idx = list(indices)
        is_full = len(idx) == self.num_envs and idx == list(range(self.num_envs))
        for name in _BATCHED_MPM_FIELDS:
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
            self.mass_sum[b] = float(np.sum(fields["alpha"] * fields["volume"] * fields["density"]))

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
        mask_i32 = np.asarray(mask, dtype=np.int32)
        wp.copy(self.reset_mask_dev, wp.array(mask_i32, dtype=int, device="cpu"))
        wp.copy(self.lane_active, self.reset_mask_dev)
        self._launch(
            self.k.reset_state_masked,
            (self.num_envs, self.launch_state_size),
            self.model,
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
                self.model,
                self.working,
                self.action_mask_dev,
                self.obs_buf,
            )
        self._launch(
            self.k.copy_state_masked,
            (self.num_envs, self.launch_state_size),
            self.working,
            self.saved_reset,
            self.reset_mask_dev,
        )
        return self.obs_buf.numpy(), self.working.status.numpy(), self.working.ledger.numpy()

    def autoreset(self, mask: HostArray) -> tuple[HostArray, HostArray]:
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
            self.model,
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )
        return self.obs_buf.numpy(), self.working.ledger.numpy()

    def step(
        self, commands: HostArray, active_mask: HostArray
    ) -> tuple[HostArray, HostArray, HostArray, HostArray]:
        cmd = np.asarray(commands, dtype=self.dtype)
        act_i32 = np.asarray(active_mask, dtype=np.int32)
        wp.copy(self.command, wp.array(cmd, dtype=self.k.real, device="cpu"))
        wp.copy(self.lane_active, wp.array(act_i32, dtype=int, device="cpu"))
        if self.device.is_cuda:
            self._compile_graphs()
            wp.capture_launch(self._step_graph)
        else:
            self._run_loop_program(self.substeps, self.command, 1)
        return (
            self.obs_buf.numpy(),
            self.working.status.numpy(),
            self.travel_x.numpy(),
            self.working.ledger.numpy(),
        )

    def download_observations(self) -> HostArray:
        self._launch(
            self.k.pack_observations,
            (self.num_envs, self.obs_launch_n),
            self.model,
            self.working,
            self.action_mask_dev,
            self.obs_buf,
        )
        return self.obs_buf.numpy()

    def download_lane_state(self, lane: int) -> dict[str, HostArray]:
        return {
            "x": self.working.x[lane].numpy(),
            "v": self.working.v[lane].numpy(),
            "F": self.working.F[lane].numpy(),
            "C": self.working.C[lane].numpy(),
            "actuator": self.working.actuator[lane].numpy(),
            "ledger": self.working.ledger[lane].numpy(),
            "status": np.asarray([int(self.working.status.numpy()[lane])], dtype=np.int32),
        }

    def close(self) -> None:
        self._step_graph = None
        self._settle_graph = None
