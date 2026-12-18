"""Run reduced-MPC TT-GK or ET-GK with full VTOL execution."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np

from examples._output import save_trajectory


from crazyflow.sim.visualize import draw_arrow, draw_line, draw_points


START = np.array([-40.0, 0.0, 10.0], dtype=np.float32)
GOAL = np.array([100.0, 0.0, 10.0], dtype=np.float32)
INITIAL_VELOCITY = np.array([1.0, 0.0, 0.0], dtype=np.float32)

# Choose "nominal", "tt", or "et".
GATEKEEPER_MODE = "et"

# Choose "sync" or "async".
EXECUTION_MODE = "async"

# Replace this with a measured conservative computation-time bound.
COMPUTE_TIME_BOUND = 1.0

# Axis-aligned tall buildings used by the gatekeeper and viewer.
#
# cx, cy, cz: building center
# hx, hy, hz: building half-sizes
TALL_BUILDINGS = (
    {
        "cx": 15.0,
        "cy": 7.0,
        "cz": 9.0,
        "hx": 3.0,
        "hy": 3.5,
        "hz": 15.0,
    },
    {
        "cx": 17.0,
        "cy": -8.5,
        "cz": 9.0,
        "hx": 3.0,
        "hy": 2.0,
        "hz": 15.0,
    },
    {
        "cx": 36.0,
        "cy": 2.0,
        "cz": 9.0,
        "hx": 3.0,
        "hy": 3.5,
        "hz": 15.0,
    },
    {
        "cx": 39.0,
        "cy": -11.5,
        "cz": 9.0,
        "hx": 3.0,
        "hy": 2.0,
        "hz": 15.0,
    },
)

CAMERA = {
    "distance": 100.0,
    "azimuth": 60.0,
    "elevation": -35.0,
    "lookat": [17.0, -8.5, 9.0],
}

# Gatekeeper sampling interval Delta t.
GATEKEEPER_PERIOD = 0.1

# Shared forward-flight speed for nominal and backup references.
CRUISE_SPEED = 12.0

WIND_ENABLED = True
# WIND_LIMITS = (4.0, 4.0, 1.0)
WIND_LIMITS = (1.0, 1.0, 0.5)
WIND_SEED = 7
WIND_TARGET_PERIOD = 3.0
WIND_TIME_CONSTANT = 0.5

# Obtained from examples/calibrate_vtol_wind_beta.py.
# DEVIATION_SLOPE = 0.671686
DEVIATION_SLOPE = 0.139494

GOAL_POSITION_TOLERANCE = 2.5
GOAL_SPEED_TOLERANCE = 8.0

# False: native MuJoCo window.
# True: Matplotlib window plus saved MuJoCo video.
RECORD = False
VIDEO_FPS = 10
VIDEO_PATH = Path(f"recorded/ {GATEKEEPER_MODE} vtol_gk.mp4")

if RECORD:
    NOMINAL_TRAJECTORY_COLOR = np.array([1.0, 0.55, 0.05, 0.95])
    BACKUP_TRAJECTORY_COLOR = np.array([0.90, 0.05, 0.05, 0.95])

# Wind arrow origins for visualization.
WIND_FIELD_X = (-120.0, 160.0)
WIND_FIELD_Y = (-50.0, 50.0)
WIND_FIELD_Z = (4.0, 12.0, 20.0, 28.0)
WIND_ARROW_SPACING = 20.0

WIND_ARROW_ORIGINS = np.array(
    [
        [x, y, z]
        for x in np.arange(
            WIND_FIELD_X[0],
            WIND_FIELD_X[1] + 0.5 * WIND_ARROW_SPACING,
            WIND_ARROW_SPACING,
        )
        for y in np.arange(
            WIND_FIELD_Y[0],
            WIND_FIELD_Y[1] + 0.5 * WIND_ARROW_SPACING,
            WIND_ARROW_SPACING,
        )
        for z in WIND_FIELD_Z
    ],
    dtype=float,
)

# WIND_ARROW_MIN_LENGTH = 0.75
# WIND_ARROW_MAX_LENGTH = 5.0
# WIND_ARROW_MIN_WIDTH = 0.025
# WIND_ARROW_MAX_WIDTH = 0.1

WIND_ARROW_MIN_LENGTH = 0.0
WIND_ARROW_MAX_LENGTH = 0.0
WIND_ARROW_MIN_WIDTH = 0.0
WIND_ARROW_MAX_WIDTH = 0.0

def draw_wind_field(sim, wind: np.ndarray) -> None:
    wind = np.asarray(wind, dtype=float)
    speed = np.linalg.norm(wind)

    if speed < 1e-3:
        return

    direction = wind / speed

    # WIND_LIMITS are componentwise bounds, so their norm is the largest
    # possible magnitude produced by the current wind generator.
    maximum_speed = np.linalg.norm(np.asarray(WIND_LIMITS, dtype=float))
    strength = np.clip(speed / maximum_speed, 0.0, 1.0)

    length = (
        WIND_ARROW_MIN_LENGTH
        + strength * (WIND_ARROW_MAX_LENGTH - WIND_ARROW_MIN_LENGTH)
    )
    width = (
        WIND_ARROW_MIN_WIDTH
        + strength * (WIND_ARROW_MAX_WIDTH - WIND_ARROW_MIN_WIDTH)
    )

    # Purple at all speeds.
    color = np.array([1.0, 0.0, 1.0, 1.0])

    displayed_vector = length * direction

    for origin in WIND_ARROW_ORIGINS:
        draw_arrow(
            sim,
            origin,
            displayed_vector,
            width=width,
            rgba=color,
        )

def draw_colored_trajectory_history(
    sim,
    positions: list[np.ndarray],
    modes: list[str],
) -> None:
    """Draw the complete trajectory in nominal and backup segments."""
    if len(positions) < 2 or not modes:
        return

    points = np.asarray(positions, dtype=float)
    run_start = 0

    while run_start < len(modes):
        mode = modes[run_start]
        run_end = run_start + 1

        while run_end < len(modes) and modes[run_end] == mode:
            run_end += 1

        color = (
            BACKUP_TRAJECTORY_COLOR
            if mode == "backup"
            else NOMINAL_TRAJECTORY_COLOR
        )
        draw_line(
            sim,
            points[run_start:run_end + 1],
            rgba=color,
            start_size=4.0,
            end_size=4.0,
        )
        run_start = run_end

def add_event_status_overlay(
    frame: np.ndarray,
    event_active: bool,
) -> np.ndarray:
    """Add the current event status in the upper-right corner."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    text = "Event-Active" if event_active else "Event-Inactive"
    color = (255, 45, 45) if event_active else (0, 255, 80)
    # font_size = max(72, image.height // 18)
    font_size = 2

    try:
        font = ImageFont.truetype(
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            font_size,
        )
    except OSError:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)

    box = draw.textbbox((0, 0), text, font=font)
    width, height = box[2] - box[0], box[3] - box[1]
    padding_x = font_size // 3
    padding_y = font_size // 5
    x = image.width - width - padding_x - 40
    y = 40

    draw.rounded_rectangle(
        (
            x - padding_x,
            y - padding_y,
            x + width + padding_x,
            y + 1.5 * height + padding_y,
        ),
        radius=14,
        fill=(0, 0, 0),
        outline=color,
        width=6,
    )
    draw.text((x, y), text, fill=color, font=font)
    return np.asarray(image)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--output", type=Path, default=Path("runs/vtol_gk.csv"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--max-iterations", type=int, default=60)
    args = parser.parse_args()

    if not np.isfinite(args.duration):
        parser.error("--duration must be finite")
    if args.duration < 0.01:
        parser.error("--duration must be at least 0.01")
    if args.max_iterations < 1:
        parser.error("--max-iterations must be positive")

    return args


def main() -> None:
    args = _parse_args()

    if GATEKEEPER_MODE not in {"nominal", "tt", "et"}:
        raise ValueError("GATEKEEPER_MODE must be 'nominal', 'tt', or 'et'")
    if EXECUTION_MODE not in {"sync", "async"}:
        raise ValueError("EXECUTION_MODE must be 'sync' or 'async'")

    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    import jax
    import jax.numpy as jnp
    import mujoco

    from crazyflow import Control, Dynamics, Sim
    from crazyflow.dynamics.vtol import initial_state
    from crazyflow.dynamics.vtol.sim import with_state_vector
    from gatekeeper import (
        HoverTerminalSet,
        ReferenceNMPC,
        ReferenceNMPCConfig,
        TTGatekeeper,
        TTGatekeeperConfig,
    )
    from crazyflow.control.vtol import VtolReference

    from gatekeeper.async_gatekeeper import AsyncGatekeeper
    from gatekeeper.environment import CuboidObstacleField3D
    from gatekeeper.models import CONTROL_DT, PHYSICS_SUBSTEPS, advance_control_interval, goal_reference_sequence
    from gatekeeper.models.wind import bounded_wind_sequence

    duration_steps = int(round(args.duration / CONTROL_DT))
    gatekeeper_steps = int(round(GATEKEEPER_PERIOD / CONTROL_DT))
    compute_bound_steps = int(np.ceil(COMPUTE_TIME_BOUND / CONTROL_DT))

    if WIND_ENABLED:
        wind_sequence = bounded_wind_sequence(
            duration_steps,
            control_dt=CONTROL_DT,
            limits=WIND_LIMITS,
            target_period=WIND_TARGET_PERIOD,
            time_constant=WIND_TIME_CONSTANT,
            seed=WIND_SEED,
        )
    else:
        wind_sequence = np.zeros((duration_steps, 3), dtype=np.float32)

    sim = Sim(
        drone="babyshark",
        dynamics=Dynamics.vtol,
        control=Control.actuator,
        freq=500,
        device="cpu",
        enable_mjx=True,
        enable_contacts=False,
        xml_path=Path(__file__).parent / "assets/vtol_city_scene.xml",
    )
    if RECORD:
        sim.max_visual_geom = duration_steps + 5000
    model = sim.data.params.model

    environment = CuboidObstacleField3D.from_dicts(TALL_BUILDINGS)
    terminal_set = HoverTerminalSet.create(model)

    backup = ReferenceNMPC(
        model,
        environment,
        terminal_set,
        ReferenceNMPCConfig(
            max_iterations=args.max_iterations,
            maneuver_horizon=10.0,
            cruise_speed=CRUISE_SPEED,
        ),
    )

    gatekeeper = TTGatekeeper(
        model,
        backup,
        environment,
        terminal_set,
        TTGatekeeperConfig(
            nominal_horizon=2.0,
            search_step=0.1,
            deviation_slope=DEVIATION_SLOPE,
            nominal_cruise_speed=CRUISE_SPEED,
            nominal_capture_distance=28.0,
        ),
    )

    async_gatekeeper = (
        AsyncGatekeeper(gatekeeper)
        if GATEKEEPER_MODE != "nominal" and EXECUTION_MODE == "async"
        else None
    )

    goal = jnp.asarray(GOAL, dtype=jnp.float32)

    @jax.jit
    def nominal_reference(state):
        references = goal_reference_sequence(
            state,
            goal,
            n_steps=1,
            cruise_speed=CRUISE_SPEED,
            capture_distance=28.0,
        )
        return VtolReference(
            references.position[0],
            references.velocity[0],
            references.acceleration[0],
            references.heading[0],
            references.transition[0],
            references.bank_limit[0],
        )

    execute_interval = jax.jit(
        lambda state, reference, wind: advance_control_interval(
            state,
            model._replace(wind=wind),
            reference,
        )
    )

    video_writer = None
    figure = None
    axis = None
    image_handle = None

    samples: list[np.ndarray] = []
    loop_cpu_ms: list[float] = []
    gatekeeper_cpu_ms: list[float] = []
    if RECORD:
        trajectory_positions: list[np.ndarray] = []
        trajectory_modes: list[str] = []
        latest_event_active = False

    gatekeeper_samples = 0
    full_gatekeeper_searches = 0
    executed_steps = 0
    backup_steps = 0
    collision_count = 0

    minimum_clearance = np.inf
    success = False

    try:
        sim.reset()

        state = initial_state(tuple(START), model)
        state = state.at[7:10].set(
            jnp.asarray(INITIAL_VELOCITY, dtype=state.dtype)
        )
        state = jax.device_put(state, sim.device)
        sim.data = with_state_vector(sim.data, state[None, None])
        if RECORD:
            trajectory_positions.append(np.asarray(state[:3]).copy())

        minimum_clearance = float(environment.minimum_clearance(state[:3]))

        gatekeeper.initialize(
            state,
            control_step=0,
            require_terminal_membership=False,
        )

        mode_label = (
            "Nominal"
            if GATEKEEPER_MODE == "nominal"
            else f"{GATEKEEPER_MODE.upper()}-GK"
        )
        print(f"Mode: {mode_label}")
        print(f"Execution mode: {EXECUTION_MODE}")
        print("Compiling computations...")

        if GATEKEEPER_MODE == "nominal":
            warm_reference = nominal_reference(state)
            zero_objective = None
        else:
            zero_objective = gatekeeper.warm_up(state, goal)
            warm_reference = gatekeeper.reference_at(0)

        warm_state, _, _ = execute_interval(
            state,
            warm_reference,
            jnp.zeros(3, dtype=jnp.float32),
        )
        jax.block_until_ready(warm_state)

        if zero_objective is None:
            print("Compilation complete.")
        else:
            print(f"Compilation complete; zero-input objective={zero_objective:.6g}")

        if async_gatekeeper is not None:
            print("Calculating initial committed plan...")
            initial_decision = gatekeeper.search_and_commit(
                state,
                goal,
                control_step=0,
            )

            if initial_decision.used_fallback:
                raise RuntimeError("Could not find a valid initial gatekeeper plan")

            print(
                f"Initial plan committed; Ts*={initial_decision.ts_star:.2f}s "
                f"search={initial_decision.search_ms:.1f}ms"
            )

        render_mode = "rgb_array" if RECORD else "human"

        if RECORD:
            sim.render(
                mode=render_mode,
                width=3840,
                height=2160,
                cam_config=CAMERA,
            )
        else:
            sim.render(
                mode=render_mode,
                width=1280,
                height=720,
                cam_config=CAMERA,
            )

        # sim.viewer.viewer.scn.flags[
        #     mujoco.mjtRndFlag.mjRND_SHADOW
        # ] = False

        if RECORD:
            VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)

            import imageio.v2 as imageio
            import matplotlib.pyplot as plt

            VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)

            video_writer = imageio.get_writer(
                str(VIDEO_PATH),
                fps=VIDEO_FPS,
                codec="libx264",
            )

            plt.ion()
            figure, axis = plt.subplots(figsize=(19.2, 10.8))
            axis.axis("off")
            figure.tight_layout(pad=0)
            plt.show(block=False)

        next_control_time = time.perf_counter()

        for control_step in range(duration_steps):
            # The complete algorithmic control-loop timer
            # starts here. Rendering, printing, and video
            # writing occur after this timer is stopped.
            loop_started = time.perf_counter()

            async_update = None
            async_requested = False

            if async_gatekeeper is not None:
                async_update = async_gatekeeper.poll(
                    state,
                    control_step=control_step,
                )

                if async_update is not None:
                    sample_index = async_update.request_step // gatekeeper_steps

                    if sample_index < len(gatekeeper_cpu_ms):
                        gatekeeper_cpu_ms[sample_index] = async_update.search_ms

            gatekeeper_sample = control_step % gatekeeper_steps == 0

            decision = None
            event_active = False
            remaining_steps = 0

            if gatekeeper_sample:
                gatekeeper_samples += 1
                gatekeeper_cpu_ms.append(0.0)

                committed = gatekeeper.committed_plan
                switching_step = (
                    committed.created_control_step
                    + committed.switch_control_steps
                )
                remaining_steps = max(switching_step - control_step, 0)

                trigger_steps = (
                    gatekeeper_steps + compute_bound_steps
                    if EXECUTION_MODE == "async"
                    else gatekeeper_steps
                )

                event_active = (
                    GATEKEEPER_MODE != "nominal"
                    and (
                        GATEKEEPER_MODE == "tt"
                        or control_step == 0
                        or remaining_steps <= trigger_steps
                    )
                )

                if RECORD:
                    latest_event_active = event_active

                if EXECUTION_MODE == "sync":
                    if event_active:
                        full_gatekeeper_searches += 1

                        decision = gatekeeper.search_and_commit(
                            state,
                            goal,
                            control_step=control_step,
                        )

                        gatekeeper_cpu_ms[-1] = decision.search_ms

                        # Recompute the remaining time using
                        # the newly committed plan. If the
                        # search failed, this remains the old
                        # committed plan.
                        committed = gatekeeper.committed_plan
                        switching_step = (
                            committed.created_control_step
                            + committed.switch_control_steps
                        )
                        remaining_steps = max(
                            switching_step - control_step,
                            0,
                        )
                elif event_active and not async_gatekeeper.busy:
                    async_requested = async_gatekeeper.request(
                        state,
                        goal,
                        control_step=control_step,
                    )

                    if async_requested:
                        full_gatekeeper_searches += 1

            if GATEKEEPER_MODE == "nominal":
                reference = nominal_reference(state)
                phase = "nominal"
            else:
                reference = gatekeeper.reference_at(control_step)
                phase = gatekeeper.mode_at(control_step)

            wind_np = wind_sequence[control_step]
            wind = jnp.asarray(wind_np, dtype=jnp.float32)

            following, dense_states, command = execute_interval(
                state,
                reference,
                wind,
            )
            jax.block_until_ready(following)

            following_np = np.asarray(following)
            dense_clearance = float(
                jnp.min(environment.minimum_clearance(dense_states[:, :3]))
            )

            minimum_clearance = min(minimum_clearance, dense_clearance)

            if not np.isfinite(following_np).all():
                raise RuntimeError("VTOL state became nonfinite")

            collision_detected = dense_clearance < 0.0

            executed_steps += 1
            if phase == "backup":
                backup_steps += 1

            if collision_detected:
                collision_count += 1
            else:
                sim.actuator_control(command[None, None])
                sim.data = with_state_vector(
                    sim.data,
                    following[None, None],
                )

                sim.data = sim.data.replace(
                    core=sim.data.core.replace(
                        steps=sim.data.core.steps + PHYSICS_SUBSTEPS,
                    )
                )

                state = following

                samples.append(
                    np.r_[
                        (control_step + 1) * CONTROL_DT,
                        following_np[:3],
                        np.asarray(reference.position),
                        following_np[7:10],
                    ]
                )
                if RECORD:
                    trajectory_positions.append(following_np[:3].copy())
                    trajectory_modes.append(phase)

            position_error = np.linalg.norm(following_np[:3] - GOAL)
            speed = np.linalg.norm(following_np[7:10])

            reference_heading = float(np.asarray(reference.heading))
            forward_direction = np.array(
                [
                    np.cos(reference_heading),
                    np.sin(reference_heading),
                    0.0,
                ]
            )

            forward_speed = max(
                float(np.dot(following_np[7:10], forward_direction)),
                0.0,
            )

            transition_reference = float(np.asarray(reference.transition))
            speed_blend_input = np.clip(
                (forward_speed - 6.0) / 10.0,
                0.0,
                1.0,
            )
            speed_blend = speed_blend_input**2 * (
                3.0 - 2.0 * speed_blend_input
            )
            wing_blend = speed_blend * transition_reference

            if wing_blend < 0.1:
                flight_mode = "hover"
            elif wing_blend < 0.8:
                flight_mode = "hybrid"
            else:
                flight_mode = "forward"

            goal_reached = bool(
                not collision_detected
                and position_error <= GOAL_POSITION_TOLERANCE
                and speed <= GOAL_SPEED_TOLERANCE
            )

            loop_cpu_ms.append((time.perf_counter() - loop_started) * 1000.0)

            # Everything below this point is excluded from
            # the loop and gatekeeper timing statistics.
            if async_update is not None:
                print(
                    f"[{control_step:5d}] "
                    f"async={async_update.reason} "
                    f"search={async_update.search_ms:.1f}ms "
                    f"validation={async_update.validation_ms:.1f}ms"
                )

            record_frame = RECORD and (
                int((control_step + 1) * CONTROL_DT * VIDEO_FPS)
                > int(control_step * CONTROL_DT * VIDEO_FPS)
            )

            if record_frame:
                # sim.viewer.viewer.cam.lookat[:] = following_np[:3]
                draw_colored_trajectory_history(
                    sim,
                    trajectory_positions,
                    trajectory_modes,
                )
                
                frame = sim.render(
                    mode="rgb_array",
                    width=3840,
                    height=2160,
                    cam_config=CAMERA,
                )
                frame = add_event_status_overlay(
                    frame,
                    latest_event_active,
                )

                viewer = sim.viewer.viewer

                draw_wind_field(sim, wind_np)

                # The XML owns the static cityscape. These
                # safety-critical buildings remain dynamic
                # viewer markers so this tuple is the single
                # source of truth for their geometry.
                for building in TALL_BUILDINGS:
                    center = np.array(
                        [
                            building["cx"],
                            building["cy"],
                            building["cz"],
                        ],
                        dtype=float,
                    )
                    half_sizes = np.array(
                        [
                            building["hx"],
                            building["hy"],
                            building["hz"],
                        ],
                        dtype=float,
                    )

                    viewer.add_marker(
                        type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=center,
                        size=half_sizes,
                        rgba=np.array([0.12, 0.15, 0.22, 1.0]),
                    )

                    # Warm windows on two visible sides.
                    window_half_height = 0.20
                    building_bottom = max(0.0, building["cz"] - building["hz"])
                    building_top = building["cz"] + building["hz"]
                    window_heights = np.arange(
                        building_bottom + 1.0,
                        building_top - window_half_height,
                        1.5,
                    )

                    front_window_x = np.linspace(
                        building["cx"] - 0.6 * building["hx"],
                        building["cx"] + 0.6 * building["hx"],
                        3,
                    )
                    side_window_y = np.linspace(
                        building["cy"] - 0.5 * building["hy"],
                        building["cy"] + 0.5 * building["hy"],
                        2,
                    )

                    window_color = np.array([1.0, 0.72, 0.25, 1.0])

                    for window_z in window_heights:
                        # Windows on the negative-y face.
                        for window_x in front_window_x:
                            viewer.add_marker(
                                type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=np.array(
                                    [
                                        window_x,
                                        building["cy"] - building["hy"] - 0.025,
                                        window_z,
                                    ]
                                ),
                                size=np.array([0.28, 0.025, 0.20]),
                                rgba=window_color,
                            )

                        # Windows on the negative-x face.
                        for window_y in side_window_y:
                            viewer.add_marker(
                                type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=np.array(
                                    [
                                        building["cx"] - building["hx"] - 0.025,
                                        window_y,
                                        window_z,
                                    ]
                                ),
                                size=np.array([0.025, 0.28, 0.20]),
                                rgba=window_color,
                            )

                draw_points(
                    sim,
                    GOAL[None, :],
                    rgba=np.array([0.1, 0.3, 0.9, 0.9]),
                    size=0.35,
                )

                if image_handle is None:
                    image_handle = axis.imshow(frame)
                else:
                    image_handle.set_data(frame)

                figure.canvas.draw_idle()
                figure.canvas.flush_events()

                import matplotlib.pyplot as plt

                plt.pause(0.001)
                video_writer.append_data(frame)

            if gatekeeper_sample:
                remaining_time = remaining_steps * CONTROL_DT

                if decision is None:
                    if async_requested:
                        event_text = "active"
                        search_text = "submitted"
                    elif (
                        EXECUTION_MODE == "async"
                        and event_active
                        and async_gatekeeper.busy
                    ):
                        event_text = "inactive"
                        search_text = "busy"
                    else:
                        event_text = "inactive"
                        search_text = "skipped"

                    print(
                        f"[{control_step:5d}] "
                        f"event={event_text} "
                        f"phase={phase:7s} "
                        f"flight={flight_mode:7s} "
                        f"wind={np.round(wind_np, 2)} "
                        f"transition={transition_reference:.2f} "
                        f"wing={wing_blend:.2f} "
                        f"v_forward={forward_speed:.2f}m/s "
                        f"position={np.round(following_np[:3], 2)} "
                        f"Trem={remaining_time:.2f}s "
                        f"clearance={dense_clearance:.3f}m "
                        f"search={search_text}"
                    )
                else:
                    if decision.validation is None:
                        candidate_clearance = "n/a"
                    else:
                        candidate_clearance = (
                            f"{decision.validation.minimum_clearance:.3f}"
                        )

                    if decision.ts_star is None:
                        ts_text = "fallback"
                    else:
                        ts_text = f"{decision.ts_star:.2f}s"

                    print(
                        f"[{control_step:5d}] "
                        f"event=active "
                        f"mode={decision.mode:18s} "
                        f"phase={phase:7s} "
                        f"wind={np.round(wind_np, 2)} "
                        f"flight={flight_mode:7s} "
                        f"transition={transition_reference:.2f} "
                        f"wing={wing_blend:.2f} "
                        f"v_forward={forward_speed:.2f}m/s "
                        f"position={np.round(following_np[:3], 2)} "
                        f"Ts*={ts_text:>8s} "
                        f"Trem={remaining_time:.2f}s "
                        f"clearance={dense_clearance:.3f}m "
                        f"candidate_min={candidate_clearance}m "
                        f"search={decision.search_ms:.1f}ms "
                        f"backup={decision.backup_ms:.1f}ms"
                    )
                
                if not RECORD:
                    # sim.viewer.viewer.cam.lookat[:] = following_np[:3]

                    viewer = sim.viewer.viewer

                    draw_wind_field(sim, wind_np)

                    # The XML owns the static cityscape. These
                    # safety-critical buildings remain dynamic
                    # viewer markers so this tuple is the single
                    # source of truth for their geometry.
                    for building in TALL_BUILDINGS:
                        center = np.array(
                            [
                                building["cx"],
                                building["cy"],
                                building["cz"],
                            ],
                            dtype=float,
                        )
                        half_sizes = np.array(
                            [
                                building["hx"],
                                building["hy"],
                                building["hz"],
                            ],
                            dtype=float,
                        )

                        viewer.add_marker(
                            type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=center,
                            size=half_sizes,
                            rgba=np.array([0.12, 0.15, 0.22, 1.0]),
                        )

                        # Warm windows on two visible sides.
                        window_half_height = 0.20
                        building_bottom = max(0.0, building["cz"] - building["hz"])
                        building_top = building["cz"] + building["hz"]
                        window_heights = np.arange(
                            building_bottom + 1.0,
                            building_top - window_half_height,
                            1.5,
                        )

                        front_window_x = np.linspace(
                            building["cx"] - 0.6 * building["hx"],
                            building["cx"] + 0.6 * building["hx"],
                            3,
                        )
                        side_window_y = np.linspace(
                            building["cy"] - 0.5 * building["hy"],
                            building["cy"] + 0.5 * building["hy"],
                            2,
                        )

                        window_color = np.array([1.0, 0.72, 0.25, 1.0])

                        for window_z in window_heights:
                            # Windows on the negative-y face.
                            for window_x in front_window_x:
                                viewer.add_marker(
                                    type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=np.array(
                                        [
                                            window_x,
                                            building["cy"] - building["hy"] - 0.025,
                                            window_z,
                                        ]
                                    ),
                                    size=np.array([0.28, 0.025, 0.20]),
                                    rgba=window_color,
                                )

                            # Windows on the negative-x face.
                            for window_y in side_window_y:
                                viewer.add_marker(
                                    type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=np.array(
                                        [
                                            building["cx"] - building["hx"] - 0.025,
                                            window_y,
                                            window_z,
                                        ]
                                    ),
                                    size=np.array([0.025, 0.28, 0.20]),
                                    rgba=window_color,
                                )

                    draw_points(
                        sim,
                        GOAL[None, :],
                        rgba=np.array([0.1, 0.3, 0.9, 0.9]),
                        size=0.35,
                    )

                    sim.render(
                        mode="human",
                        width=1280,
                        height=720,
                        cam_config=CAMERA,
                    )

            if collision_detected:
                print(
                    f"Collision-clearance violation at control step {control_step}."
                )
                break

            if goal_reached:
                success = True
                print("Goal reached.")
                break

            if EXECUTION_MODE == "async":
                next_control_time += CONTROL_DT
                remaining_wall_time = (
                    next_control_time - time.perf_counter()
                )

                if remaining_wall_time > 0.0:
                    time.sleep(remaining_wall_time)
    finally:
        if video_writer is not None:
            video_writer.close()

        if async_gatekeeper is not None:
            async_gatekeeper.close()

        sim.close()

    loop_cpu_array = np.asarray(loop_cpu_ms, dtype=float)
    gatekeeper_cpu_array = np.asarray(gatekeeper_cpu_ms, dtype=float)

    mean_loop_cpu = float(np.mean(loop_cpu_array))
    p95_loop_cpu = float(np.percentile(loop_cpu_array, 95))
    mean_gatekeeper_cpu = float(np.mean(gatekeeper_cpu_array))
    p95_gatekeeper_cpu = float(np.percentile(gatekeeper_cpu_array, 95))

    backup_usage = 100.0 * backup_steps / executed_steps
    search_percentage = (
        100.0 * full_gatekeeper_searches / gatekeeper_samples
    )

    print()
    print(f"Success: {success} | Collisions: {collision_count}")
    print(f"Min clearance: {minimum_clearance:.3f} m")
    print(
        f"Mean loop CPU: {mean_loop_cpu:.3f} ms | "
        f"p95 loop: {p95_loop_cpu:.3f} ms"
    )
    print(
        f"Mean GK CPU: {mean_gatekeeper_cpu:.3f} ms | "
        f"p95 GK: {p95_gatekeeper_cpu:.3f} ms"
    )
    print(f"Backup usage: {backup_usage:.1f}%")
    print(
        f"Full GK searches: {full_gatekeeper_searches} / "
        f"{gatekeeper_samples} samples ({search_percentage:.1f}%)"
    )

    save_trajectory(
        np.asarray(samples),
        args.output,
        args.plot,
        f"Babyshark reduced-MPC {GATEKEEPER_MODE.upper()}-GK",
    )

    if RECORD:
        print(f"Video: {VIDEO_PATH}")


if __name__ == "__main__":
    main()
