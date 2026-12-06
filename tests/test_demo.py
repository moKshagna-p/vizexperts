import pytest

from vizexperts.demo import generate
from vizexperts.inspection import inspect


@pytest.mark.parametrize(
    "photo,expected",
    [
        ("BG_00.png", ["present"] * 5),
        ("BG_01_Missing_two_nuts.png", ["present", "missing", "present", "present", "missing"]),
        ("BG_02_Dim_lighting.png", ["present"] * 5),
        ("BG_03_Alignment_review.png", ["uncertain"] * 5),
    ],
)
def test_generated_demo_runs_through_the_actual_inspector(tmp_path, photo, expected):
    generate(tmp_path)
    result = inspect(tmp_path, tmp_path / photo)
    assert [part.status for part in result.parts] == [*expected, "not_observable"]
