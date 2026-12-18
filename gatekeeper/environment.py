"""Differentiable geometric safety checks for gatekeeper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import jax.numpy as jnp
import numpy as np
from jax import Array


# Conservative sphere containing every Babyshark collision box.
# Derived from crazyflow/drones/babyshark.xml.
BABYSHARK_ENCLOSING_RADIUS = 1.3282319074619462


@dataclass(frozen=True)
class SphereObstacleField3D:
    """Spherical obstacles with a conservatively inflated vehicle footprint."""

    centers: Array
    radii: Array
    vehicle_radius: float = BABYSHARK_ENCLOSING_RADIUS
    safety_margin: float = 0.5

    @classmethod
    def from_dicts(
        cls,
        obstacles: Sequence[Mapping[str, float]],
        *,
        vehicle_radius: float = BABYSHARK_ENCLOSING_RADIUS,
        safety_margin: float = 0.5,
    ) -> SphereObstacleField3D:
        centers = jnp.asarray(
            [[ob["cx"], ob["cy"], ob["cz"]] for ob in obstacles],
            dtype=jnp.float32,
        )
        radii = jnp.asarray([ob["r"] for ob in obstacles], dtype=jnp.float32)

        if centers.shape != (len(obstacles), 3):
            raise ValueError("obstacle centers must have shape (n_obstacles, 3)")
        if radii.shape != (len(obstacles),):
            raise ValueError("obstacle radii must have shape (n_obstacles,)")
        if not np.isfinite(vehicle_radius) or vehicle_radius <= 0:
            raise ValueError("vehicle_radius must be finite and positive")
        if not np.isfinite(safety_margin) or safety_margin < 0:
            raise ValueError("safety_margin must be finite and nonnegative")
        if np.any(np.asarray(radii) <= 0):
            raise ValueError("all obstacle radii must be positive")

        return cls(
            centers=centers,
            radii=radii,
            vehicle_radius=float(vehicle_radius),
            safety_margin=float(safety_margin),
        )

    @property
    def inflation(self) -> float:
        """Vehicle radius plus the separately defined safety buffer."""
        return self.vehicle_radius + self.safety_margin

    def clearances(self, position: Array) -> Array:
        """Return body-inflated clearance to every obstacle.

        ``position`` may have shape ``(3,)`` or arbitrary leading dimensions
        followed by ``3``. The returned shape adds an obstacle dimension.
        """
        position = jnp.asarray(position)
        if position.shape[-1] != 3:
            raise ValueError("position must end with dimension 3")

        if self.centers.shape[0] == 0:
            return jnp.full(
                position.shape[:-1] + (1,),
                jnp.inf,
                dtype=position.dtype,
            )

        offsets = position[..., None, :] - self.centers
        center_distances = jnp.linalg.norm(offsets, axis=-1)
        return center_distances - self.radii - self.inflation

    def minimum_clearance(self, position: Array) -> Array:
        """Return minimum body-inflated obstacle clearance."""
        return jnp.min(self.clearances(position), axis=-1)

    def min_signed_distance(self, state_or_position: np.ndarray) -> tuple[float, int]:
        """NumPy-facing diagnostic returning ``(minimum_clearance, index)``."""
        value = np.asarray(state_or_position, dtype=float)
        position = value[:3]
        clearances = np.asarray(self.clearances(jnp.asarray(position)))
        index = int(np.argmin(clearances))
        return float(clearances[index]), index

    def in_collision(self, state_or_position: np.ndarray) -> bool:
        clearance, _ = self.min_signed_distance(state_or_position)
        return clearance <= 0.0


@dataclass(frozen=True)
class CuboidObstacleField3D:
    """Axis-aligned cuboids with an inflated spherical vehicle footprint."""

    centers: Array
    half_sizes: Array
    vehicle_radius: float = BABYSHARK_ENCLOSING_RADIUS
    safety_margin: float = 0.5

    @classmethod
    def from_dicts(
        cls,
        obstacles: Sequence[Mapping[str, float]],
        *,
        vehicle_radius: float = BABYSHARK_ENCLOSING_RADIUS,
        safety_margin: float = 0.5,
    ) -> CuboidObstacleField3D:
        centers = jnp.asarray(
            [[ob["cx"], ob["cy"], ob["cz"]] for ob in obstacles],
            dtype=jnp.float32,
        ).reshape((-1, 3))

        half_sizes = jnp.asarray(
            [[ob["hx"], ob["hy"], ob["hz"]] for ob in obstacles],
            dtype=jnp.float32,
        ).reshape((-1, 3))

        if not np.isfinite(np.asarray(centers)).all():
            raise ValueError("cuboid centers must be finite")
        if not np.isfinite(np.asarray(half_sizes)).all():
            raise ValueError("cuboid half-sizes must be finite")
        if np.any(np.asarray(half_sizes) <= 0.0):
            raise ValueError("all cuboid half-sizes must be positive")
        if not np.isfinite(vehicle_radius) or vehicle_radius <= 0.0:
            raise ValueError("vehicle_radius must be finite and positive")
        if not np.isfinite(safety_margin) or safety_margin < 0.0:
            raise ValueError("safety_margin must be finite and nonnegative")

        return cls(
            centers=centers,
            half_sizes=half_sizes,
            vehicle_radius=float(vehicle_radius),
            safety_margin=float(safety_margin),
        )

    @property
    def inflation(self) -> float:
        """Vehicle enclosing radius plus the safety margin."""
        return self.vehicle_radius + self.safety_margin

    def clearances(self, position: Array) -> Array:
        """Return inflated signed distance to every cuboid."""
        position = jnp.asarray(position)

        if position.shape[-1] != 3:
            raise ValueError("position must end with dimension 3")

        if self.centers.shape[0] == 0:
            return jnp.full(
                position.shape[:-1] + (1,),
                jnp.inf,
                dtype=position.dtype,
            )

        offsets = jnp.abs(position[..., None, :] - self.centers) - self.half_sizes

        outside = jnp.maximum(offsets, 0.0)
        outside_squared = jnp.sum(outside**2, axis=-1)

        safe_squared = jnp.where(
            outside_squared > 0.0,
            outside_squared,
            1.0,
        )

        outside_distance = jnp.where(
            outside_squared > 0.0,
            jnp.sqrt(safe_squared),
            0.0,
        )
        inside_distance = jnp.minimum(
            jnp.max(offsets, axis=-1),
            0.0,
        )

        signed_distance = outside_distance + inside_distance

        return signed_distance - self.inflation

    def minimum_clearance(
        self,
        position: Array,
    ) -> Array:
        """Return minimum inflated cuboid clearance."""
        return jnp.min(
            self.clearances(position),
            axis=-1,
        )

    def min_signed_distance(
        self,
        state_or_position: np.ndarray,
    ) -> tuple[float, int]:
        """Return minimum clearance and building index."""
        value = np.asarray(
            state_or_position,
            dtype=float,
        )
        position = value[:3]

        clearances = np.asarray(self.clearances(jnp.asarray(position)))
        index = int(np.argmin(clearances))

        return float(clearances[index]), index

    def in_collision(
        self,
        state_or_position: np.ndarray,
    ) -> bool:
        clearance, _ = self.min_signed_distance(state_or_position)
        return clearance <= 0.0
