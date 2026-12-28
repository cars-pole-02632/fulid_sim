import numpy as np
import pytest

from fluid_sim.boundary import make_cylinder_mask
from fluid_sim.lattice import macroscopic_values
from fluid_sim.solver import (
    DivergenceError,
    SolverConfig,
    load_config,
    make_initial,
    run,
    save_config,
    step,
)


def test_make_initial_has_expected_shape_and_velocity():
    ny, nx, speed = 5, 12, 0.08

    distributions = make_initial(ny, nx, speed)
    density, velocity = macroscopic_values(distributions)

    assert distributions.shape == (ny, nx, 9)
    assert np.allclose(density, 1.0)
    assert np.allclose(velocity[..., 0], speed)
    assert np.any(velocity[..., 1] != 0.0)
    assert np.max(np.abs(velocity[..., 1])) <= 0.01 * speed


def test_step_preserves_uniform_flow_without_obstacles():
    speed = 0.05
    distributions = np.broadcast_to(
        make_initial(1, 1, speed), (4, 8, 9)
    ).copy()

    result = step(
        distributions,
        tau=0.8,
        mask=np.zeros((4, 8), dtype=bool),
        inlet_velocity=np.array([speed, 0.0]),
    )

    assert np.allclose(result, distributions, atol=1e-14)


def test_step_does_not_modify_input():
    distributions = make_initial(4, 8, 0.05)
    original = distributions.copy()

    step(
        distributions,
        tau=0.8,
        mask=np.zeros((4, 8), dtype=bool),
        inlet_velocity=np.array([0.05, 0.0]),
    )

    assert np.array_equal(distributions, original)


def test_step_remains_finite_around_a_cylinder():
    ny, nx = 12, 24
    mask = make_cylinder_mask(ny, nx, cx=8, cy=ny / 2, r=2)
    distributions = make_initial(ny, nx, 0.04)

    for _ in range(100):
        distributions = step(
            distributions,
            tau=0.8,
            mask=mask,
            inlet_velocity=np.array([0.04, 0.0]),
        )

    assert np.all(np.isfinite(distributions))


def test_save_and_load_config_round_trip(tmp_path):
    config = SolverConfig(
        ny=50,
        nx=100,
        diameter=10.0,
        speed=0.08,
        steps=500,
        reynolds=150.0,
        save_every=50,
    )
    config_path = tmp_path / "config.json"

    save_config(config, config_path)
    loaded = load_config(config_path)

    assert loaded == config


def test_run_yields_expected_steps_shapes_and_finite_values():
    config = SolverConfig(
        nx=100,
        ny=50,
        diameter=10,
        steps=300,
        save_every=100,
    )

    counts = []
    for count, density, velocity in run(config):
        counts.append(count)
        assert density.shape == (config.ny, config.nx)
        assert velocity.shape == (config.ny, config.nx, 2)
        assert np.all(np.isfinite(density))
        assert np.all(np.isfinite(velocity))

    assert counts == [100, 200, 300]


def test_run_raises_divergence_error_on_unstable_parameters():
    config = SolverConfig(
        nx=100,
        ny=50,
        diameter=10,
        speed=1.0,
        reynolds=100000,
        steps=300,
        save_every=100,
    )

    with pytest.raises(DivergenceError) as exc_info:
        for _ in run(config):
            pass

    message = str(exc_info.value)
    assert "歩目" in message or "回目" in message
