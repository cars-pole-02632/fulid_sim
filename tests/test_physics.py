import numpy as np
import pytest

from fluid_sim.lattice import D2Q9_VELOCITIES, equilibrium_distribution, macroscopic_values
from fluid_sim.physics import collide, initial_distribution, relaxation_time


def test_relaxation_time_uses_lattice_viscosity_relation():
    assert relaxation_time(speed=0.1, diameter=20, reynolds=100) == pytest.approx(0.56)


@pytest.mark.parametrize(
    ("speed", "diameter", "reynolds"),
    [(0, 20, 100), (0.1, 0, 100), (0.1, 20, 0), (-0.1, 20, 100)],
)
def test_relaxation_time_rejects_nonpositive_parameters(speed, diameter, reynolds):
    with pytest.raises(ValueError):
        relaxation_time(speed, diameter, reynolds)


def test_initial_distribution_has_requested_uniform_macroscopic_values():
    velocity = np.array([0.08, -0.03])
    distributions = initial_distribution(3, 5, velocity, density=1.2)
    density, recovered_velocity = macroscopic_values(distributions)

    assert distributions.shape == (3, 5, 9)
    assert np.allclose(density, 1.2)
    assert np.allclose(recovered_velocity, velocity)


def test_initial_distribution_rejects_invalid_dimensions_or_velocity():
    with pytest.raises(ValueError):
        initial_distribution(0, 3, [0.05, 0.0])
    with pytest.raises(ValueError):
        initial_distribution(2, 3, [0.05])


def test_collision_preserves_equilibrium_and_does_not_modify_input():
    distributions = initial_distribution(2, 4, [0.05, 0.01], density=1.1)
    original = distributions.copy()

    result = collide(distributions, tau=0.8)

    assert np.allclose(result, distributions, atol=1e-14)
    assert np.array_equal(distributions, original)


def test_collision_preserves_cell_density_and_momentum_without_modifying_input():
    rng = np.random.default_rng(42)
    distributions = rng.uniform(0.01, 1.0, size=(3, 4, 9))
    original = distributions.copy()
    before_density = distributions.sum(axis=-1)
    before_momentum = distributions @ D2Q9_VELOCITIES

    result = collide(distributions, tau=0.9)

    after_density = result.sum(axis=-1)
    after_momentum = result @ D2Q9_VELOCITIES
    assert np.allclose(after_density, before_density, atol=1e-12)
    assert np.allclose(after_momentum, before_momentum, atol=1e-12)
    assert np.array_equal(distributions, original)


@pytest.mark.parametrize("tau", [0.5, 0.0, -1.0, np.inf, np.nan])
def test_collision_rejects_invalid_tau(tau):
    with pytest.raises(ValueError):
        collide(np.ones((2, 3, 9)), tau)


def test_collision_rejects_invalid_distribution_shape():
    with pytest.raises(ValueError, match="shape"):
        collide(np.ones((2, 3, 8)), tau=0.8)


def test_collision_rejects_cells_with_nonpositive_density():
    distributions = equilibrium_distribution(1.0, np.zeros((1, 1, 2)))
    distributions[0, 0, :] = 0.0
    with pytest.raises(ValueError, match="density"):
        collide(distributions, tau=0.8)
