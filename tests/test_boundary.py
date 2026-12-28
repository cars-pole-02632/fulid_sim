import numpy as np
import pytest

from fluid_sim.boundary import bounce_back
from fluid_sim.lattice import D2Q9_OPPOSITE


def test_bounce_back_reverses_directions_only_at_solid_cells():
    distributions = np.arange(2 * 3 * 9, dtype=np.float64).reshape(2, 3, 9)
    original = distributions.copy()
    mask = np.array([[False, True, False], [True, False, False]])

    result = bounce_back(distributions, mask)

    assert np.array_equal(result[mask], original[mask][:, D2Q9_OPPOSITE])
    assert np.array_equal(result[~mask], original[~mask])
    assert np.array_equal(distributions, original)


def test_bounce_back_rejects_mismatched_mask_shape():
    distributions = np.zeros((2, 3, 9))
    mask = np.zeros((2, 2), dtype=bool)

    with pytest.raises(ValueError, match="mask shape"):
        bounce_back(distributions, mask)
