"""The still-air what-if (SOURCES §297): off in every profile until the user decides; charged symmetric when on."""
import numpy as np

from coxswain.hydro.wind import AeroModel
from coxswain.physics import PROFILES


def test_no_profile_charges_still_air_yet():
    for name, profile in PROFILES.items():
        assert profile.still_air is False, name


def test_symmetric_still_air_has_no_yaw_or_roll_moment():
    aero = AeroModel()
    v = np.array([4.5, 0.0, 0.0])
    f_sym, m_sym = aero.loads(np.zeros(3), v, np.eye(3), symmetric=True)
    f_one, m_one = aero.loads(np.zeros(3), v, np.eye(3))
    assert np.allclose(f_sym, f_one)                  # the same drag
    assert f_sym[0] < 0.0 and abs(f_sym[1]) < 1e-12
    assert abs(m_sym[0]) < 1e-12 and abs(m_sym[2]) < 1e-12   # no roll, no yaw
    assert abs(m_one[2]) > 0.1                         # the one-sided lump would yaw the boat


def test_excess_is_zero_in_calm():
    aero = AeroModel()
    f, m = aero.excess_loads(np.zeros(3), np.array([4.5, 0.0, 0.0]), np.eye(3))
    assert np.allclose(f, 0.0) and np.allclose(m, 0.0)
