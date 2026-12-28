import numpy as np

from fluid_sim.lattice import (
    C,
    W,
    D2Q9_OPPOSITE,
    D2Q9_VELOCITIES,
    D2Q9_WEIGHTS,
    equilibrium_distribution,
    macroscopic_values,
)


def test_d2q9_constants_have_expected_shapes_and_sums():
    assert D2Q9_VELOCITIES.shape == (9, 2)
    assert D2Q9_WEIGHTS.shape == (9,)
    assert np.isclose(D2Q9_WEIGHTS.sum(), 1.0)
    assert np.array_equal(C, D2Q9_VELOCITIES)
    assert np.array_equal(W, D2Q9_WEIGHTS)


def test_reversing_direction_is_opposite():
    for direction, velocity in enumerate(D2Q9_VELOCITIES):
        opposite = D2Q9_VELOCITIES[D2Q9_OPPOSITE[direction]]
        assert np.array_equal(opposite, -velocity)


def test_rest_equilibrium_reproduces_density_and_zero_velocity():
    density = np.array([[1.0, 1.2], [0.8, 1.0]])
    velocity = np.zeros(density.shape + (2,))

    distributions = equilibrium_distribution(density, velocity)
    recovered_density, recovered_velocity = macroscopic_values(distributions)

    assert distributions.shape == density.shape + (9,)
    assert np.allclose(recovered_density, density)
    assert np.allclose(recovered_velocity, 0.0)


def test_equilibrium_with_uniform_flow_is_momentum_consistent():
    density = 1.1
    velocity = np.array([0.08, -0.03])

    distributions = equilibrium_distribution(density, velocity)
    recovered_density, recovered_velocity = macroscopic_values(distributions)

    assert np.isclose(recovered_density, density)
    assert np.allclose(recovered_velocity, velocity, atol=1e-12)


def test_distribution_moments_use_the_last_dimension():
    distributions = np.ones((4, 5, 9))
    density, velocity = macroscopic_values(distributions)

    assert density.shape == (4, 5)
    assert velocity.shape == (4, 5, 2)
    assert np.allclose(density, 9.0)
    assert np.allclose(velocity, 0.0)
