import numpy as np

from fluid_sim.boundary import make_cylinder_mask
from fluid_sim.lattice import macroscopic_values
from fluid_sim.solver import make_initial, step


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
