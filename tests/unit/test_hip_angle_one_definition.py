"""The hip's strength is read on one angle everywhere (SOURCES §268, §292; STRUCTURAL_ISSUES S17).

§268 found the model's "hip" is the trunk-to-thigh angle, lumbar spine and pelvis included, and mapped it onto the
anatomical hip (Telfer et al. 2023) before reading Anderson's strength and Silder's passive hip on it. The trunk's
muscle model did; the muscle check kept the lumped angle until §292. Both now call one function.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research", "crew"), os.path.join(ROOT, "research", "biorow"),
                os.path.join(ROOT, "research", "blade")]

import muscle_capacity as MC  # noqa: E402
import rung2_trunk_modules as TM  # noqa: E402


def test_the_stroke_maps_onto_the_populations_anatomical_hip():
    th = np.radians(np.linspace(67.0, 180.0, 50))
    a = TM.anatomical_hip(th, th)
    assert abs(np.degrees(a[0]) - TM.TELFER_HIP_FINISH_DEG) < 1e-9
    assert abs(np.degrees(a[-1]) - TM.TELFER_HIP_CATCH_DEG) < 1e-9
    assert np.allclose(np.diff(a) / np.diff(th), TM.anatomical_hip_slope(th))


def test_the_trunk_model_reads_the_same_function():
    stub = type("S", (), {"th": np.radians(np.linspace(70.0, 175.0, 20))})()
    h = np.radians(120.0)
    assert TM.TrunkMuscles.anatomical_hip(stub, h) == TM.anatomical_hip(h, stub.th)
    assert TM.TrunkMuscles._anat_slope(stub) == TM.anatomical_hip_slope(stub.th)


def test_the_muscle_check_defaults_to_the_anatomical_hip_with_held_strength():
    assert MC.HIP_ANGLE == "anatomical" and MC.BEYOND_TESTED == "held"


def test_the_passive_hip_resists_flexion_at_the_catch():
    """Silder's passive hip is extensor-positive at the catch's anatomical hip with the knee bent: it helps the drive."""
    assert TM.silder_passive_hip_extension(np.radians(120.8), np.radians(123.0)) > 0.0
