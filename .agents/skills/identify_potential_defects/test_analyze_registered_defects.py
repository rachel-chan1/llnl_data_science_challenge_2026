"""Focused tests for registered defect-analysis primitives."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from mcp.server.fastmcp import FastMCP
mcp = FastMCP("CT Visualization Tools")


MODULE_PATH = Path(__file__).with_name("analyze_registered_defects.py")
SPEC = importlib.util.spec_from_file_location("defect_analysis", MODULE_PATH)
analysis = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(analysis)


@mcp.tool()
def test_cross_section_points_stay_inside_radius() -> None:
    points = analysis.cross_section_uv(12.0, 2.0)
    assert points.shape[1] == 2
    assert np.all(np.sum(points * points, axis=1) <= 144.0)
    assert np.any(np.all(points == 0, axis=1))


@mcp.tool()
def test_orthonormal_basis() -> None:
    direction = np.array([2.0, 3.0, 4.0])
    u, v = analysis.orthonormal_basis(direction)
    unit = direction / np.linalg.norm(direction)
    assert np.isclose(np.dot(u, unit), 0)
    assert np.isclose(np.dot(v, unit), 0)
    assert np.isclose(np.dot(u, v), 0)
    assert np.isclose(np.linalg.norm(u), 1)
    assert np.isclose(np.linalg.norm(v), 1)


@mcp.tool()
def test_longest_false_run() -> None:
    values = np.array([True, False, False, True, False])
    assert analysis.longest_false_run(values) == 2


@mcp.tool()
def test_missing_strut_classifies_high() -> None:
    records = []
    for identifier in range(30):
        records.append({
            "id": identifier,
            "unit_cell_edge_idx": 1,
            "support_fraction": 1.0,
            "longest_unsupported_fraction": 0.0,
            "median_cross_section_area": 100.0,
            "median_lateral_offset": 1.0,
        })
    records[0]["support_fraction"] = 0.0
    records[0]["longest_unsupported_fraction"] = 1.0
    analysis.classify_struts(records)
    assert records[0]["tier"] == "high"
    assert "missing" in records[0]["categories"]
    assert "broken/disconnected" in records[0]["categories"]


@mcp.tool()
def test_xyz_registration_bounds(tmp_path: Path) -> None:
    registration = tmp_path / "registered.json"
    registration.write_text(
        '{"junctions":[{"id":0,"position":[2,3,4]},'
        '{"id":1,"position":[7,8,9]}],'
        '"struts":[{"id":5,"junction0":0,"junction1":1}]}',
        encoding="utf-8",
    )
    loaded = analysis.load_registration(registration, (10, 10, 10))
    assert loaded["struts"][0]["id"] == 5
