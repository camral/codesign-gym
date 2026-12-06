"""Batched device-side convergence, safeguarded Newton, and diagnostic reductions.

Direct multi-environment mirror of ``iteration.py``. Every kernel operates over
a leading batch dimension ``B`` with per-lane active masks and per-lane
``live_counts[b]`` bounds so converged lanes exit immediately, dead MPM grid
nodes are skipped, and zero float64 atomics are used in reductions.
"""

from functools import lru_cache
from types import SimpleNamespace

import warp as wp

from ...contracts.metrics import (
    COUNT_BACKTRACKS,
    COUNT_LINE_SEARCH_TRIALS,
    COUNT_LINEAR_SOLVES,
    COUNT_NEWTON_ITERATIONS,
)
from ...contracts.status_codes import (
    ROOT_INVALID_INITIAL,
    ROOT_LINE_SEARCH_FAILED,
    ROOT_LINEAR_FAILED,
    ROOT_MAX_NEWTON,
    ROOT_OK,
)
from .kernels import kernels

ITER_REDUCE_BLOCK = 128


@lru_cache(maxsize=12)
def batched_iteration_kernels(
    dim: "int", precision: "str", vector_width: "int | None" = None
) -> "SimpleNamespace":
    """Return cached batched Newton, backtracking and linear-residual control kernels."""
    k = kernels(dim, precision)
    real, Parameters = k.real, k.Parameters
    D = dim if vector_width is None else vector_width
    vec = wp.types.vector(length=D, dtype=real)
    module = f"envs.soft_walker.engine.warp_native.batched_iteration_d{dim}_v{D}_{precision}_v2"

    @wp.kernel(module=module, enable_backward=False)
    def maximum(
        x: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        norm: wp.array(dtype=real),
        bad: wp.array(dtype=int),
    ):
        b, lane = wp.tid()
        if active[b] == 0:
            return
        n_items = live_counts[b]
        val = real(0)
        is_bad = int(0)
        i = lane
        while i < n_items:
            xi = x[b, i]
            for axis in range(D):
                val = wp.max(val, wp.abs(xi[axis]))
                if not wp.isfinite(xi[axis]):
                    is_bad = 1
            i += ITER_REDUCE_BLOCK
        max_val = wp.tile_max(wp.tile(val))[0]
        any_bad = wp.tile_max(wp.tile(is_bad))[0]
        if lane == 0:
            norm[b] = max_val
            if any_bad != 0:
                bad[b] = 1

    @wp.kernel(module=module, enable_backward=False)
    def linear_error(
        ax: wp.array2d(dtype=vec),
        rhs: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        sums: wp.array2d(dtype=real),
    ):
        b, lane = wp.tid()
        if active[b] == 0:
            return
        n_items = live_counts[b]
        s0 = real(0)
        s1 = real(0)
        i = lane
        while i < n_items:
            diff = ax[b, i] - rhs[b, i]
            s0 = s0 + wp.dot(diff, diff)
            s1 = s1 + wp.dot(rhs[b, i], rhs[b, i])
            i += ITER_REDUCE_BLOCK
        t0 = wp.tile_sum(wp.tile(s0))[0]
        t1 = wp.tile_sum(wp.tile(s1))[0]
        if lane == 0:
            sums[b, 0] = t0
            sums[b, 1] = t1

    @wp.kernel(module=module, enable_backward=False)
    def negate(
        x: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        out: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= live_counts[b]:
            return
        out[b, i] = -x[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def fallback(
        x: wp.array2d(dtype=vec),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        bad: wp.array(dtype=int),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= live_counts[b]:
            return
        if bad[b] != 0:
            x[b, i] = vec()

    @wp.kernel(module=module, enable_backward=False)
    def initialize(
        norm: wp.array(dtype=real),
        bad: wp.array(dtype=int),
        previous_status: wp.array(dtype=int),
        lane_active: wp.array(dtype=int),
        cfg: Parameters,
        code: wp.array(dtype=int),
        counts: wp.array2d(dtype=int),
        condition: wp.array(dtype=int),
        residual: wp.array(dtype=real),
        any_newton: wp.array(dtype=int),
    ):
        b = wp.tid()
        if lane_active[b] == 0:
            condition[b] = 0
            return
        code[b] = ROOT_OK
        if bad[b] != 0 or previous_status[b] != 0 or not wp.isfinite(norm[b]):
            code[b] = ROOT_INVALID_INITIAL
        for c in range(counts.shape[1]):
            counts[b, c] = 0
        residual[b] = norm[b]
        cond = int(code[b] == ROOT_OK and norm[b] > cfg.atol)
        condition[b] = cond
        if cond != 0:
            wp.atomic_max(any_newton, 0, 1)

    @wp.kernel(module=module, enable_backward=False)
    def start_linesearch(
        sums: wp.array2d(dtype=real),
        cfg: Parameters,
        code: wp.array(dtype=int),
        counts: wp.array2d(dtype=int),
        condition: wp.array(dtype=int),
        line_condition: wp.array(dtype=int),
        accepted: wp.array(dtype=int),
        max_linear: wp.array(dtype=real),
        any_line: wp.array(dtype=int),
    ):
        b = wp.tid()
        if condition[b] == 0:
            line_condition[b] = 0
            accepted[b] = 0
            return
        denominator = sums[b, 1] if sums[b, 1] > real(0) else real(1)
        error = wp.sqrt(sums[b, 0] / denominator)
        max_linear[b] = wp.max(max_linear[b], error)
        counts[b, COUNT_LINEAR_SOLVES] = counts[b, COUNT_LINEAR_SOLVES] + 1
        if not wp.isfinite(error) or error > cfg.linear_limit:
            code[b] = ROOT_LINEAR_FAILED
            condition[b] = 0
        counts[b, COUNT_LINE_SEARCH_TRIALS] = 0
        accepted[b] = 0
        lc = int(code[b] == ROOT_OK)
        line_condition[b] = lc
        if lc != 0:
            wp.atomic_max(any_line, 0, 1)

    @wp.kernel(module=module, enable_backward=False)
    def candidate(
        q: wp.array2d(dtype=vec),
        delta: wp.array2d(dtype=vec),
        counts: wp.array2d(dtype=int),
        line_condition: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        out: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if line_condition[b] == 0 or i >= live_counts[b]:
            return
        scale = wp.pow(real(0.5), real(counts[b, COUNT_LINE_SEARCH_TRIALS]))
        out[b, i] = q[b, i] + scale * delta[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def assess(
        norm: wp.array(dtype=real),
        bad: wp.array(dtype=int),
        cfg: Parameters,
        residual: wp.array(dtype=real),
        code: wp.array(dtype=int),
        counts: wp.array2d(dtype=int),
        line_condition: wp.array(dtype=int),
        accepted: wp.array(dtype=int),
        any_line: wp.array(dtype=int),
    ):
        b = wp.tid()
        if line_condition[b] == 0:
            accepted[b] = 0
            return
        scale = wp.pow(real(0.5), real(counts[b, COUNT_LINE_SEARCH_TRIALS]))
        sufficient = (
            norm[b] <= (real(1) - cfg.armijo * scale) * residual[b] or norm[b] <= cfg.atol
        )
        success = bad[b] == 0 and wp.isfinite(norm[b]) and sufficient
        accepted[b] = int(success)
        counts[b, COUNT_LINE_SEARCH_TRIALS] = counts[b, COUNT_LINE_SEARCH_TRIALS] + 1
        if success:
            residual[b] = norm[b]
            counts[b, COUNT_BACKTRACKS] = (
                counts[b, COUNT_BACKTRACKS] + counts[b, COUNT_LINE_SEARCH_TRIALS] - 1
            )
            line_condition[b] = 0
        elif counts[b, COUNT_LINE_SEARCH_TRIALS] >= cfg.max_backtracks:
            counts[b, COUNT_BACKTRACKS] = (
                counts[b, COUNT_BACKTRACKS] + counts[b, COUNT_LINE_SEARCH_TRIALS] - 1
            )
            code[b] = ROOT_LINE_SEARCH_FAILED
            line_condition[b] = 0
        if line_condition[b] != 0:
            wp.atomic_max(any_line, 0, 1)

    @wp.kernel(module=module, enable_backward=False)
    def accept(
        candidate_q: wp.array2d(dtype=vec),
        candidate_r: wp.array2d(dtype=vec),
        accepted: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        q: wp.array2d(dtype=vec),
        r: wp.array2d(dtype=vec),
    ):
        b, i = wp.tid()
        if accepted[b] != 0 and i < live_counts[b]:
            q[b, i] = candidate_q[b, i]
            r[b, i] = candidate_r[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def finish_iteration(
        residual: wp.array(dtype=real),
        cfg: Parameters,
        code: wp.array(dtype=int),
        counts: wp.array2d(dtype=int),
        condition: wp.array(dtype=int),
        any_newton: wp.array(dtype=int),
    ):
        b = wp.tid()
        if condition[b] == 0:
            return
        counts[b, COUNT_NEWTON_ITERATIONS] = counts[b, COUNT_NEWTON_ITERATIONS] + 1
        if (
            counts[b, COUNT_NEWTON_ITERATIONS] >= cfg.max_newton
            and residual[b] > cfg.atol
            and code[b] == ROOT_OK
        ):
            code[b] = ROOT_MAX_NEWTON
        cond = int(code[b] == ROOT_OK and residual[b] > cfg.atol)
        condition[b] = cond
        if cond != 0:
            wp.atomic_max(any_newton, 0, 1)

    return SimpleNamespace(**locals())
