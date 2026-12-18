"""Simple asynchronous wrapper for the VTOL gatekeeper."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
from jax import Array

from gatekeeper.models.vtol_closed_loop import (
    CONTROL_DT,
    ReferenceSequence,
    rollout_reference_sequence,
)
from gatekeeper.tt_gatekeeper import TTGatekeeper
from gatekeeper.types import CandidateTrajectory, CommittedPlan, GatekeeperDecision
from gatekeeper.validation import ValidationResult, validate_trajectory


@dataclass(frozen=True)
class AsyncUpdate:
    """Result of one completed asynchronous search."""

    request_step: int
    accepted: bool
    reason: str
    search_ms: float
    validation_ms: float
    validation: ValidationResult | None


def _trim_references(
    references: ReferenceSequence,
    elapsed_steps: int,
) -> ReferenceSequence | None:
    if elapsed_steps >= references.position.shape[0]:
        return None

    return ReferenceSequence(
        position=references.position[elapsed_steps:],
        velocity=references.velocity[elapsed_steps:],
        acceleration=references.acceleration[elapsed_steps:],
        heading=references.heading[elapsed_steps:],
        transition=references.transition[elapsed_steps:],
        bank_limit=references.bank_limit[elapsed_steps:],
        terminal_center=references.terminal_center,
        maneuver_terminal_velocity=references.maneuver_terminal_velocity,
    )


class AsyncGatekeeper:
    """Run gatekeeper searches without stopping aircraft execution."""

    def __init__(self, gatekeeper: TTGatekeeper):
        self.gatekeeper = gatekeeper
        self.worker_gatekeeper = TTGatekeeper(
            gatekeeper.model,
            gatekeeper.backup,
            gatekeeper.environment,
            gatekeeper.terminal_set,
            gatekeeper.config,
        )
        self._rollout = jax.jit(
            lambda current_state, remaining_references: rollout_reference_sequence(
                current_state,
                gatekeeper.model,
                remaining_references,
            )
        )

        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="gatekeeper",
        )
        self.future: Future | None = None

    @property
    def busy(self) -> bool:
        return self.future is not None

    def _search(
        self,
        state: Array,
        goal: Array,
        control_step: int,
        committed_plan: CommittedPlan,
    ) -> tuple[int, GatekeeperDecision, CandidateTrajectory | None]:
        self.worker_gatekeeper.set_committed_plan(committed_plan)

        decision = self.worker_gatekeeper.search_and_commit(
            state,
            goal,
            control_step=control_step,
        )

        candidate = None if decision.used_fallback else self.worker_gatekeeper.last_candidate
        return control_step, decision, candidate

    def request(
        self,
        state: Array,
        goal: Array,
        *,
        control_step: int,
    ) -> bool:
        """Submit a search if the worker is free."""
        if self.busy:
            return False

        self.future = self.executor.submit(
            self._search,
            jnp.array(state),
            jnp.array(goal),
            control_step,
            self.gatekeeper.committed_plan,
        )
        return True

    def poll(
        self,
        state: Array,
        *,
        control_step: int,
    ) -> AsyncUpdate | None:
        """Accept or reject a completed candidate from the current state."""
        if self.future is None or not self.future.done():
            return None

        future = self.future
        self.future = None

        try:
            request_step, decision, candidate = future.result()
        except Exception as error:
            return AsyncUpdate(
                request_step=control_step,
                accepted=False,
                reason=f"search_error: {error}",
                search_ms=0.0,
                validation_ms=0.0,
                validation=None,
            )

        if candidate is None:
            return AsyncUpdate(
                request_step=request_step,
                accepted=False,
                reason="no_candidate",
                search_ms=decision.search_ms,
                validation_ms=0.0,
                validation=decision.validation,
            )

        elapsed_steps = max(control_step - request_step, 0)
        references = _trim_references(candidate.references, elapsed_steps)

        if references is None:
            return AsyncUpdate(
                request_step=request_step,
                accepted=False,
                reason="candidate_expired",
                search_ms=decision.search_ms,
                validation_ms=0.0,
                validation=None,
            )

        validation_started = time.perf_counter()
        rollout = self._rollout(state, references)
        jax.block_until_ready(rollout.final_state)

        validation = validate_trajectory(
            state,
            references,
            rollout,
            self.gatekeeper.environment,
            self.gatekeeper.terminal_set,
            deviation_slope=self.gatekeeper.config.deviation_slope,
        )

        validation_ms = (time.perf_counter() - validation_started) * 1000.0

        if not validation.valid:
            return AsyncUpdate(
                request_step=request_step,
                accepted=False,
                reason=validation.reason,
                search_ms=decision.search_ms,
                validation_ms=validation_ms,
                validation=validation,
            )

        switch_steps = max(candidate.switch_control_steps - elapsed_steps, 0)

        self.gatekeeper.set_committed_plan(
            CommittedPlan(
                references=references,
                created_control_step=control_step,
                switch_control_steps=switch_steps,
                ts_star=switch_steps * CONTROL_DT,
            )
        )

        return AsyncUpdate(
            request_step=request_step,
            accepted=True,
            reason="accepted",
            search_ms=decision.search_ms,
            validation_ms=validation_ms,
            validation=validation,
        )

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=True)
