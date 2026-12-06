"""Batched restarted right-preconditioned GMRES with per-lane Arnoldi early exit.

Direct multi-environment mirror of ``adaptive_gmres.py``. Solves ``B``
independent linear systems ``A_b x_b = b_b`` in lockstep inside one CUDA graph,
using per-lane active masks so converged lanes exit immediately and retain
exact per-lane tolerances and residuals.

Key optimizations (zero physics/tolerance change):
- Fuses two-pass classical Gram-Schmidt, residual norm, Givens rotation, and
  basis normalization into a single block-per-lane kernel (``_REDUCE_BLOCK=256``)
  using ``wp.tile_sum`` (zero float64 atomics).
- Register-resident fast path when a lane's active DOF count ``n_b <= 256``
  (holds ``w[b, lane]`` in a register across both CGS passes and normalization).
- Supports per-lane dynamic active length ``live_counts[b]`` (used by MPM so
  GMRES only touches live compact grid nodes ``0..live[b]-1`` instead of the
  full padded grid capacity).
"""

from functools import lru_cache
from types import SimpleNamespace
from typing import Callable

import warp as wp
from warp._src.types import type_length, type_scalar_type

from ._solver_limits import ADAPTIVE_GMRES_MAX_RESTART

@lru_cache(maxsize=24)
def _batched_gmres_kernels(dtype: "type", reduce_block: "int" = 256) -> "SimpleNamespace":
    """Return cached fused batched Arnoldi, Givens rotation, and backsolve kernels."""
    real = type_scalar_type(dtype)
    tag = f"{real.__name__}_{type_length(dtype)}_b{reduce_block}"
    module = f"envs.soft_walker.engine.warp_native.batched_gmres_{tag}_v5"
    RB = wp.constant(int(reduce_block))

    @wp.kernel(module=module, enable_backward=False)
    def copy_masked(
        src: wp.array2d(dtype=dtype),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        dst: wp.array2d(dtype=dtype),
    ):
        b, i = wp.tid()
        if active[b] == 0 or i >= live_counts[b]:
            return
        dst[b, i] = src[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def init_zero_guess(
        rhs: wp.array2d(dtype=dtype),
        active: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        rtol: real,
        atol: real,
        maxiter: int,
        x: wp.array2d(dtype=dtype),
        r: wp.array2d(dtype=dtype),
        bnorm: wp.array(dtype=real),
        rnorm: wp.array(dtype=real),
        state: wp.array2d(dtype=int),
        tolerance: wp.array(dtype=real),
        condition: wp.array(dtype=int),
        any_outer: wp.array(dtype=int),
    ):
        """Zero x, copy rhs -> r, compute ||rhs||^2, and initialize outer loop controls."""
        b, lane = wp.tid()
        if active[b] == 0:
            if lane == 0:
                condition[b] = 0
            return
        n_items = live_counts[b]
        acc = real(0)
        i = lane
        while i < n_items:
            rv = rhs[b, i]
            x[b, i] = dtype(0.0)
            r[b, i] = rv
            acc = acc + wp.dot(rv, rv)
            i += RB
        total = wp.tile_sum(wp.tile(acc))[0]
        if lane == 0:
            bnorm[b] = total
            rnorm[b] = total
            for k in range(4):
                state[b, k] = 0
            tol_sq = wp.max(atol * atol, rtol * rtol * total)
            tolerance[b] = tol_sq
            valid = wp.isfinite(total)
            if not valid:
                state[b, 2] = 2
            cond = int(valid and total > tol_sq and maxiter > 0)
            condition[b] = cond
            if cond != 0:
                wp.atomic_max(any_outer, 0, 1)

    @wp.kernel(module=module, enable_backward=False)
    def begin_cycle_and_seed(
        residual: wp.array2d(dtype=dtype),
        rnorm: wp.array(dtype=real),
        condition: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        state: wp.array2d(dtype=int),
        rhs: wp.array2d(dtype=real),
        basis: wp.array3d(dtype=dtype),
        current: wp.array2d(dtype=dtype),
        inner: wp.array(dtype=int),
        any_inner: wp.array(dtype=int),
    ):
        """Initialize restart cycle controls and seed basis[b, 0] = r / ||r||."""
        b, lane = wp.tid()
        if condition[b] == 0:
            if lane == 0:
                inner[b] = 0
            return
        n_items = live_counts[b]
        beta = wp.sqrt(rnorm[b])
        if lane == 0:
            state[b, 1] = 0
            state[b, 3] = state[b, 3] + 1
            for k in range(rhs.shape[1]):
                rhs[b, k] = real(0)
            rhs[b, 0] = beta
            inner[b] = 1
            wp.atomic_max(any_inner, 0, 1)
        inv_beta = real(1) / beta
        i = lane
        while i < n_items:
            val = residual[b, i] * inv_beta
            basis[b, 0, i] = val
            current[b, i] = val
            i += RB

    @wp.kernel(module=module, enable_backward=False)
    def arnoldi_cgs2_rotate_next(
        w: wp.array2d(dtype=dtype),
        basis: wp.array3d(dtype=dtype),
        tolerance: wp.array(dtype=real),
        maxiter: int,
        live_counts: wp.array(dtype=int),
        state: wp.array2d(dtype=int),
        hessenberg: wp.array3d(dtype=real),
        cosine: wp.array2d(dtype=real),
        sine: wp.array2d(dtype=real),
        rhs: wp.array2d(dtype=real),
        current: wp.array2d(dtype=dtype),
        inner: wp.array(dtype=int),
        any_inner: wp.array(dtype=int),
    ):
        """Fused CGS2 (2-pass orthogonalize) + norm + Givens rotation + next_basis."""
        b, lane = wp.tid()
        if inner[b] == 0:
            return
        n_items = live_counts[b]
        column = state[b, 1]

        if n_items <= RB:
            # Register-resident fast path (1 element per thread; covers Spring2D & MPM2D)
            in_bounds = lane < n_items
            wv = dtype(0.0)
            if in_bounds:
                wv = w[b, lane]
            for second_pass in range(2):
                for k in range(column + 1):
                    bk = dtype(0.0)
                    acc = real(0)
                    if in_bounds:
                        bk = basis[b, k, lane]
                        acc = wp.dot(wv, bk)
                    proj = wp.tile_sum(wp.tile(acc))[0]
                    if in_bounds:
                        wv = wv - proj * bk
                    if lane == 0:
                        if second_pass == 0:
                            hessenberg[b, k, column] = proj
                        else:
                            hessenberg[b, k, column] = hessenberg[b, k, column] + proj
            acc_n = real(0)
            if in_bounds:
                acc_n = wp.dot(wv, wv)
            rnorm_sq = wp.tile_sum(wp.tile(acc_n))[0]
        else:
            # General path for n_items > 256 (Beam3D, HexFEM3D, MPM3D)
            for second_pass in range(2):
                for k in range(column + 1):
                    acc = real(0)
                    i = lane
                    while i < n_items:
                        acc = acc + wp.dot(w[b, i], basis[b, k, i])
                        i += RB
                    proj = wp.tile_sum(wp.tile(acc))[0]
                    i = lane
                    while i < n_items:
                        w[b, i] = w[b, i] - proj * basis[b, k, i]
                        i += RB
                    if lane == 0:
                        if second_pass == 0:
                            hessenberg[b, k, column] = proj
                        else:
                            hessenberg[b, k, column] = hessenberg[b, k, column] + proj
            acc_n = real(0)
            i = lane
            while i < n_items:
                wv_g = w[b, i]
                acc_n = acc_n + wp.dot(wv_g, wv_g)
                i += RB
            rnorm_sq = wp.tile_sum(wp.tile(acc_n))[0]

        # Givens rotation on lane 0, broadcast inv_norm via tile_sum
        inv_norm_lane = real(0)
        if lane == 0:
            lower = wp.sqrt(rnorm_sq)
            hessenberg[b, column + 1, column] = lower
            for k in range(column):
                a = hessenberg[b, k, column]
                bv = hessenberg[b, k + 1, column]
                hessenberg[b, k, column] = cosine[b, k] * a + sine[b, k] * bv
                hessenberg[b, k + 1, column] = -sine[b, k] * a + cosine[b, k] * bv
            a = hessenberg[b, column, column]
            bv = hessenberg[b, column + 1, column]
            scale = wp.max(wp.abs(a), wp.abs(bv))
            denominator = real(0)
            if scale > real(0):
                denominator = scale * wp.sqrt((a / scale) ** real(2) + (bv / scale) ** real(2))
            state[b, 0] = state[b, 0] + 1
            if not wp.isfinite(denominator) or denominator == real(0):
                state[b, 2] = 1
                inner[b] = 0
            else:
                c = a / denominator
                s = bv / denominator
                cosine[b, column] = c
                sine[b, column] = s
                hessenberg[b, column, column] = denominator
                hessenberg[b, column + 1, column] = real(0)
                gv = rhs[b, column]
                rhs[b, column] = c * gv
                rhs[b, column + 1] = -s * gv
                state[b, 1] = column + 1
                estimate = rhs[b, column + 1] * rhs[b, column + 1]
                keep = int(
                    estimate > tolerance[b]
                    and lower > real(0)
                    and column + 1 < hessenberg.shape[2]
                    and state[b, 0] < maxiter
                )
                inner[b] = keep
                if keep != 0:
                    wp.atomic_max(any_inner, 0, 1)
                    inv_norm_lane = real(1) / lower

        inv_norm = wp.tile_sum(wp.tile(inv_norm_lane))[0]
        if inv_norm > real(0):
            next_col = column + 1
            if n_items <= RB:
                if lane < n_items:
                    val = wv * inv_norm
                    basis[b, next_col, lane] = val
                    current[b, lane] = val
            else:
                i = lane
                while i < n_items:
                    val = w[b, i] * inv_norm
                    basis[b, next_col, i] = val
                    current[b, i] = val
                    i += RB

    @wp.kernel(module=module, enable_backward=False)
    def backsolve_and_combine(
        hessenberg: wp.array3d(dtype=real),
        rhs: wp.array2d(dtype=real),
        basis: wp.array3d(dtype=dtype),
        condition: wp.array(dtype=int),
        state: wp.array2d(dtype=int),
        live_counts: wp.array(dtype=int),
        coefficients: wp.array2d(dtype=real),
        out: wp.array2d(dtype=dtype),
    ):
        """Solve upper-triangular H y = g on lane 0, then form w = V y across the block."""
        b, lane = wp.tid()
        if condition[b] == 0:
            return
        n_items = live_counts[b]
        count = state[b, 1]
        dummy = int(0)
        if lane == 0:
            for ii in range(count):
                row = count - 1 - ii
                value = rhs[b, row]
                for col in range(row + 1, count):
                    value = value - hessenberg[b, row, col] * coefficients[b, col]
                coefficients[b, row] = value / hessenberg[b, row, row]
            dummy = 1
        _sync = wp.tile_sum(wp.tile(dummy))[0]
        if _sync != 0:
            i = lane
            while i < n_items:
                val = dtype(0.0)
                for col in range(count):
                    val = val + coefficients[b, col] * basis[b, col, i]
                out[b, i] = val
                i += RB

    @wp.kernel(module=module, enable_backward=False)
    def add(
        update: wp.array2d(dtype=dtype),
        condition: wp.array(dtype=int),
        live_counts: wp.array(dtype=int),
        x: wp.array2d(dtype=dtype),
    ):
        b, i = wp.tid()
        if condition[b] == 0 or i >= live_counts[b]:
            return
        x[b, i] = x[b, i] + update[b, i]

    @wp.kernel(module=module, enable_backward=False)
    def norm_and_assess(
        r: wp.array2d(dtype=dtype),
        tolerance: wp.array(dtype=real),
        maxiter: int,
        max_cycles: int,
        live_counts: wp.array(dtype=int),
        state: wp.array2d(dtype=int),
        rnorm: wp.array(dtype=real),
        condition: wp.array(dtype=int),
        any_outer: wp.array(dtype=int),
    ):
        """Compute ||r||^2 and update outer restart condition in one block kernel."""
        b, lane = wp.tid()
        if condition[b] == 0:
            return
        n_items = live_counts[b]
        acc = real(0)
        i = lane
        while i < n_items:
            rv = r[b, i]
            acc = acc + wp.dot(rv, rv)
            i += RB
        total = wp.tile_sum(wp.tile(acc))[0]
        if lane == 0:
            rnorm[b] = total
            valid = wp.isfinite(total)
            if not valid:
                state[b, 2] = 2
            keep = int(
                valid
                and total > tolerance[b]
                and state[b, 0] < maxiter
                and state[b, 3] < max_cycles
                and state[b, 2] == 0
            )
            condition[b] = keep
            if keep != 0:
                wp.atomic_max(any_outer, 0, 1)

    return SimpleNamespace(**locals())


class BatchedAdaptiveGMRES:
    """Reusable batched GMRES(k) preserving per-lane equations, tolerances, and budgets."""

    def __init__(
        self,
        batch_size: int,
        n: int,
        dtype: type,
        device: wp.Device,
        *,
        restart: int = 20,
        tol: float = 1e-10,
        atol: float = 0.0,
        maxiter: int = 240,
        live_counts: wp.array | None = None,
        reduce_block: int | None = None,
    ) -> None:
        scalar_dofs = n * type_length(dtype)
        self.batch_size = int(batch_size)
        self.n = int(n)
        self.dtype = dtype
        self.real = type_scalar_type(dtype)
        self.device = device
        self.restart = min(int(restart), int(maxiter), scalar_dofs)
        if not 1 <= self.restart <= ADAPTIVE_GMRES_MAX_RESTART or maxiter < 1:
            raise ValueError("Invalid GMRES capacity")
        self.tol = float(tol)
        self.atol = float(atol)
        self.maxiter = int(maxiter)
        self.max_cycles = (self.maxiter + self.restart - 1) // self.restart
        if reduce_block is None:
            self.reduce_block = 128 if self.n <= 128 else (256 if self.n <= 256 else 512)
        else:
            self.reduce_block = int(reduce_block)
        self.k = _batched_gmres_kernels(dtype, self.reduce_block)

        B, m, real = self.batch_size, self.restart, self.real
        self.live_counts = (
            wp.full(B, n, dtype=int, device=device) if live_counts is None else live_counts
        )
        self.r = wp.zeros((B, n), dtype=dtype, device=device)
        self.w = wp.zeros((B, n), dtype=dtype, device=device)
        self.current = wp.zeros((B, n), dtype=dtype, device=device)
        self.temporary = wp.zeros((B, n), dtype=dtype, device=device)
        self.basis = wp.zeros((B, m, n), dtype=dtype, device=device)
        self.hessenberg = wp.zeros((B, m + 1, m), dtype=real, device=device)
        self.cosine = wp.zeros((B, m), dtype=real, device=device)
        self.sine = wp.zeros((B, m), dtype=real, device=device)
        self.g = wp.zeros((B, m + 1), dtype=real, device=device)
        self.coefficients = wp.zeros((B, m), dtype=real, device=device)
        self.bnorm = wp.zeros(B, dtype=real, device=device)
        self.rnorm = wp.zeros(B, dtype=real, device=device)
        self.tolerance = wp.zeros(B, dtype=real, device=device)
        self.state = wp.zeros((B, 4), dtype=int, device=device)
        self.condition = wp.zeros(B, dtype=int, device=device)
        self.inner = wp.zeros(B, dtype=int, device=device)
        self.any_outer = wp.zeros(1, dtype=int, device=device)
        self.any_inner = wp.zeros(1, dtype=int, device=device)

    def _launch(self, kernel: wp.Kernel, dim, *args) -> None:
        wp.launch(kernel, dim=dim, inputs=list(args), device=self.device, record_tape=False)

    def _launch_tiled(self, kernel: wp.Kernel, dim, *args) -> None:
        wp.launch(
            kernel,
            dim=dim,
            block_dim=self.reduce_block,
            inputs=list(args),
            device=self.device,
            record_tape=False,
        )

    def solve(
        self,
        matvec: Callable[[wp.array, wp.array, wp.array, float, float, wp.array], None],
        precond: Callable[[wp.array, wp.array, wp.array], None] | None,
        rhs: wp.array,
        x: wp.array,
        active: wp.array,
    ) -> None:
        """Solve A_b x_b = rhs_b in place for all lanes with active[b] != 0 (zero initial guess)."""
        B, n = self.batch_size, self.n
        k = self.k

        self.any_outer.zero_()
        self._launch_tiled(
            k.init_zero_guess,
            (B, self.reduce_block),
            rhs,
            active,
            self.live_counts,
            self.real(self.tol),
            self.real(self.atol),
            self.maxiter,
            x,
            self.r,
            self.bnorm,
            self.rnorm,
            self.state,
            self.tolerance,
            self.condition,
            self.any_outer,
        )

        def arnoldi() -> None:
            if precond is None:
                self._launch(k.copy_masked, (B, n), self.current, self.inner, self.live_counts, self.temporary)
            else:
                precond(self.current, self.temporary, self.inner)
            matvec(self.temporary, self.w, self.w, 1.0, 0.0, self.inner)
            self.any_inner.zero_()
            self._launch_tiled(
                k.arnoldi_cgs2_rotate_next,
                (B, self.reduce_block),
                self.w,
                self.basis,
                self.tolerance,
                self.maxiter,
                self.live_counts,
                self.state,
                self.hessenberg,
                self.cosine,
                self.sine,
                self.g,
                self.current,
                self.inner,
                self.any_inner,
            )

        def restart_cycle() -> None:
            self.any_inner.zero_()
            self._launch_tiled(
                k.begin_cycle_and_seed,
                (B, self.reduce_block),
                self.r,
                self.rnorm,
                self.condition,
                self.live_counts,
                self.state,
                self.g,
                self.basis,
                self.current,
                self.inner,
                self.any_inner,
            )
            wp.capture_while(self.any_inner, arnoldi)
            self._launch_tiled(
                k.backsolve_and_combine,
                (B, self.reduce_block),
                self.hessenberg,
                self.g,
                self.basis,
                self.condition,
                self.state,
                self.live_counts,
                self.coefficients,
                self.w,
            )
            if precond is None:
                self._launch(k.copy_masked, (B, n), self.w, self.condition, self.live_counts, self.temporary)
            else:
                precond(self.w, self.temporary, self.condition)
            self._launch(k.add, (B, n), self.temporary, self.condition, self.live_counts, x)
            matvec(x, rhs, self.r, -1.0, 1.0, self.condition)
            self.any_outer.zero_()
            self._launch_tiled(
                k.norm_and_assess,
                (B, self.reduce_block),
                self.r,
                self.tolerance,
                self.maxiter,
                self.max_cycles,
                self.live_counts,
                self.state,
                self.rnorm,
                self.condition,
                self.any_outer,
            )

        wp.capture_while(self.any_outer, restart_cycle)
