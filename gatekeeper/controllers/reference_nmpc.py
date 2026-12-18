"""Reduced-order MPC for full-dynamics VTOL backup references."""

from __future__ import annotations

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from crazyflow.dynamics.vtol import VtolModel
from gatekeeper.environment import (
    SphereObstacleField3D,
)
from gatekeeper.models.vtol_closed_loop import (
    CONTROL_DT,
    acceleration_reference_sequence,
    rollout_reference_sequence,
)
from gatekeeper.terminal_set import (
    HoverTerminalSet,
)
from gatekeeper.types import BackupPlan

# Crazyflow must be imported before SciPy.
from scipy.optimize import Bounds, minimize  # noqa: E402


@dataclass(frozen=True)
class ReferenceNMPCConfig:
    """Configuration for the position/velocity MPC."""

    knot_dt: float = 0.2
    maneuver_horizon: float = 10.0
    hover_horizon: float = 10.0
    cruise_speed: float = 12.0

    acceleration_lower: tuple[
        float,
        float,
        float,
    ] = (
        -2.0,
        -2.0,
        -4.0,
    )
    acceleration_upper: tuple[
        float,
        float,
        float,
    ] = (
        2.0,
        2.0,
        4.0,
    )

    goal_stage_weight: float = 0.05
    goal_terminal_weight: float = 20.0
    acceleration_weight: float = 0.1
    slew_weight: float = 0.25
    terminal_velocity_weight: float = 1000.0
    obstacle_weight: float = 5000.0
    terminal_clearance_weight: float = 5000.0
    obstacle_softness: float = 0.2

    max_iterations: int = 60
    ftol: float = 1e-7
    gtol: float = 1e-5

    def __post_init__(self) -> None:
        _ = self.knot_steps
        _ = self.n_knots
        _ = self.hover_steps

        lower = np.asarray(self.acceleration_lower)
        upper = np.asarray(self.acceleration_upper)

        if lower.shape != (3,) or upper.shape != (3,):
            raise ValueError("acceleration bounds must contain three values")

        if np.any(lower >= upper):
            raise ValueError("each lower bound must be below its upper bound")

        if self.max_iterations < 1:
            raise ValueError("max_iterations must be positive")

        if self.obstacle_softness <= 0.0:
            raise ValueError("obstacle_softness must be positive")

        if not np.isfinite(self.cruise_speed) or self.cruise_speed <= 0.0:
            raise ValueError("cruise_speed must be finite and positive")

    @staticmethod
    def _steps(
        duration: float,
        step: float,
        name: str,
    ) -> int:
        raw = duration / step
        rounded = int(round(raw))

        if rounded < 1 or not np.isclose(
            raw,
            rounded,
        ):
            raise ValueError(f"{name} must be a positive integer multiple of {step}")

        return rounded

    @property
    def knot_steps(self) -> int:
        return self._steps(
            self.knot_dt,
            CONTROL_DT,
            "knot_dt",
        )

    @property
    def n_knots(self) -> int:
        return self._steps(
            self.maneuver_horizon,
            self.knot_dt,
            "maneuver_horizon",
        )

    @property
    def hover_steps(self) -> int:
        return self._steps(
            self.hover_horizon,
            CONTROL_DT,
            "hover_horizon",
        )


class ReferenceNMPC:
    """Generate one backup reference with a reduced model.

    The optimizer uses only position and velocity. Its result is rolled
    out once through the complete Crazyflow controller and 21-state VTOL
    dynamics.
    """

    def __init__(
        self,
        model: VtolModel,
        environment: SphereObstacleField3D,
        terminal_set: HoverTerminalSet,
        config: ReferenceNMPCConfig = (ReferenceNMPCConfig()),
    ):
        self.model = model
        self.environment = environment
        self.terminal_set = terminal_set
        self.config = config

        self._value_and_gradient = jax.jit(jax.value_and_grad(self._objective))
        self._materialize_jit = jax.jit(self._materialize)

    def _coarse_rollout(
        self,
        initial_state: Array,
        accelerations: Array,
    ) -> tuple[Array, Array]:
        """Propagate position and velocity at the knot rate."""
        dt = self.config.knot_dt

        def advance(
            carry: tuple[Array, Array],
            acceleration: Array,
        ):
            (
                position,
                velocity,
            ) = carry

            following_position = position + dt * velocity + 0.5 * dt**2 * acceleration
            following_velocity = velocity + dt * acceleration

            return (
                (
                    following_position,
                    following_velocity,
                ),
                (
                    following_position,
                    following_velocity,
                ),
            )

        (
            _,
            (
                positions,
                velocities,
            ),
        ) = jax.lax.scan(
            advance,
            (
                initial_state[:3],
                initial_state[7:10],
            ),
            accelerations,
        )

        return (
            positions,
            velocities,
        )

    def _objective(
        self,
        flat_accelerations: Array,
        initial_state: Array,
        goal: Array,
    ) -> Array:
        accelerations = flat_accelerations.reshape(
            (
                self.config.n_knots,
                3,
            )
        )

        (
            positions,
            velocities,
        ) = self._coarse_rollout(
            initial_state,
            accelerations,
        )

        clearances = self.environment.minimum_clearance(positions)
        softness = self.config.obstacle_softness
        obstacle_violation = jax.nn.softplus(-clearances / softness) * softness

        terminal_clearance = (
            self.environment.minimum_clearance(positions[-1]) - self.terminal_set.position_radius
        )
        terminal_clearance_violation = jax.nn.softplus(-terminal_clearance / softness) * softness

        stage_goal_error = jnp.mean(
            jnp.sum(
                (positions - goal) ** 2,
                axis=1,
            )
        )
        terminal_goal_error = jnp.sum((positions[-1] - goal) ** 2)
        acceleration_cost = jnp.mean(
            jnp.sum(
                accelerations**2,
                axis=1,
            )
        )
        terminal_velocity_cost = jnp.sum(velocities[-1] ** 2)

        differences = jnp.diff(
            accelerations,
            axis=0,
        )
        slew_cost = jnp.sum(differences**2) / max(
            self.config.n_knots - 1,
            1,
        )

        return (
            self.config.goal_stage_weight * stage_goal_error
            + self.config.goal_terminal_weight * terminal_goal_error
            + self.config.acceleration_weight * acceleration_cost
            + self.config.slew_weight * slew_cost
            + self.config.terminal_velocity_weight * terminal_velocity_cost
            + self.config.obstacle_weight * jnp.mean(obstacle_violation**2)
            + self.config.terminal_clearance_weight * terminal_clearance_violation**2
        )

    def _materialize(
        self,
        flat_accelerations: Array,
        initial_state: Array,
    ):
        accelerations = flat_accelerations.reshape(
            (
                self.config.n_knots,
                3,
            )
        )

        references = acceleration_reference_sequence(
            initial_state,
            accelerations,
            knot_steps=(self.config.knot_steps),
            hover_steps=(self.config.hover_steps),
            cruise_speed=(self.config.cruise_speed),
        )

        rollout = rollout_reference_sequence(
            initial_state,
            self.model,
            references,
        )

        return (
            references,
            rollout,
        )

    def warm_up(
        self,
        initial_state: Array,
        goal: Array,
    ) -> float:
        """Compile the objective and full rollout."""
        initial_state = jnp.asarray(
            initial_state,
            dtype=jnp.float32,
        )
        goal = jnp.asarray(
            goal,
            dtype=jnp.float32,
        )

        zeros = jnp.zeros(
            (self.config.n_knots * 3,),
            dtype=jnp.float32,
        )

        (
            value,
            gradient,
        ) = self._value_and_gradient(
            zeros,
            initial_state,
            goal,
        )
        jax.block_until_ready(gradient)

        _, rollout = self._materialize_jit(
            zeros,
            initial_state,
        )
        jax.block_until_ready(rollout.final_state)

        return float(value)

    def solve(
        self,
        initial_state: Array,
        goal: Array,
    ) -> BackupPlan | None:
        """Solve once from an all-zero acceleration vector."""
        initial_np = np.asarray(
            initial_state,
            dtype=float,
        )
        goal_np = np.asarray(
            goal,
            dtype=float,
        )

        if initial_np.shape != (21,):
            raise ValueError("initial_state must have shape (21,)")
        if goal_np.shape != (3,):
            raise ValueError("goal must have shape (3,)")
        if not np.isfinite(initial_np).all():
            raise ValueError("initial_state must be finite")
        if not np.isfinite(goal_np).all():
            raise ValueError("goal must be finite")

        initial_jax = jnp.asarray(
            initial_np,
            dtype=jnp.float32,
        )
        goal_jax = jnp.asarray(
            goal_np,
            dtype=jnp.float32,
        )

        initial_guess = np.zeros(
            self.config.n_knots * 3,
            dtype=float,
        )

        lower = np.tile(
            np.asarray(self.config.acceleration_lower),
            self.config.n_knots,
        )
        upper = np.tile(
            np.asarray(self.config.acceleration_upper),
            self.config.n_knots,
        )

        def objective(
            flat_accelerations: np.ndarray,
        ) -> tuple[
            float,
            np.ndarray,
        ]:
            (
                value,
                gradient,
            ) = self._value_and_gradient(
                jnp.asarray(
                    flat_accelerations,
                    dtype=jnp.float32,
                ),
                initial_jax,
                goal_jax,
            )

            return (
                float(value),
                np.asarray(
                    gradient,
                    dtype=np.float64,
                ),
            )

        started = time.perf_counter()

        try:
            result = minimize(
                objective,
                initial_guess,
                jac=True,
                method="L-BFGS-B",
                bounds=Bounds(
                    lower,
                    upper,
                ),
                options={
                    "maxiter": (self.config.max_iterations),
                    "ftol": (self.config.ftol),
                    "gtol": (self.config.gtol),
                    "maxls": 20,
                },
            )
        except Exception:
            return None

        solve_ms = (time.perf_counter() - started) * 1000.0

        if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
            return None

        accelerations = np.asarray(
            result.x,
            dtype=np.float32,
        ).reshape(
            (
                self.config.n_knots,
                3,
            )
        )

        objective = float(result.fun)
        solver_message = str(result.message)

        try:
            references, rollout = self._materialize_jit(
                jnp.asarray(accelerations),
                initial_jax,
            )
            jax.block_until_ready(rollout.final_state)

            path_clearances = np.asarray(
                self.environment.minimum_clearance(rollout.dense_states[..., :3])
            )
            path_collision = bool(np.any(path_clearances < 0.0))
            terminal_valid = self.terminal_set.contains(
                rollout.final_state,
                references.terminal_center,
            )

            if path_collision or not terminal_valid:
                accelerations = np.zeros_like(accelerations)
                references, rollout = self._materialize_jit(
                    jnp.asarray(accelerations),
                    initial_jax,
                )
                jax.block_until_ready(rollout.final_state)

                value, _ = self._value_and_gradient(
                    jnp.asarray(accelerations.reshape(-1)),
                    initial_jax,
                    goal_jax,
                )
                objective = float(value)
                solver_message += "; used zero-acceleration fallback"
        except Exception:
            return None

        return BackupPlan(
            acceleration_knots=accelerations,
            references=references,
            rollout=rollout,
            objective=objective,
            solve_ms=solve_ms,
            solver_success=bool(result.success),
            solver_message=solver_message,
        )
