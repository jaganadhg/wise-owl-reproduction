"""Hand-calculated regression values from the project specification (section 18).

These four numbers are the acceptance gate for the scoring engine. They are
derived from the paper's formulas by hand, not from any observed output.
"""

from __future__ import annotations

import math

import pytest

from wiseowl.metrics import connection, hierarchical_breadth, well_defined, well_described


def test_well_described_seven_of_ten(index, settings):
    """10 entities, 7 documented -> 10 * 7/10 = 7.0"""
    result = well_described.evaluate(index("ten_of_seven_documented"), settings)
    assert result.score == pytest.approx(7.0)
    assert result.components["documented"] == 7
    assert result.components["total"] == 10


def test_well_defined_mock_two_entities():
    """A: 0.4*0.8 + 0.6*0.6 = 0.68; B: no definition -> 0; S_def = 10*0.68/2 = 3.4"""
    score = well_defined.combine_scores(
        [
            well_defined.EntityScores(relevance=0.8, adequacy=0.6, has_definition=True),
            well_defined.EntityScores(relevance=None, adequacy=0.0, has_definition=False),
        ],
        relevance_weight=0.4,
        adequacy_weight=0.6,
    )
    assert score.per_entity[0] == pytest.approx(0.68)
    assert score.per_entity[1] == pytest.approx(0.0)
    assert score.score == pytest.approx(3.4)


def test_connection_two_entities_one_property(index, settings):
    """Cov=1, Div=0.2, Rich=log11(2); S_conn = 10*(0.7 + 0.04 + 0.1*ln2/ln11)"""
    expected = 10 * (0.7 + 0.2 * 0.2 + 0.1 * (math.log(2) / math.log(11)))
    result = connection.evaluate(index("two_connected"), settings)
    assert result.components["coverage"] == pytest.approx(1.0)
    assert result.components["diversity"] == pytest.approx(0.2)
    assert result.components["richness"] == pytest.approx(math.log(2) / math.log(11))
    assert result.score == pytest.approx(expected)
    assert result.score == pytest.approx(7.689065, abs=1e-6)


def test_hierarchy_depth_five_breadth_three(balanced_index, settings):
    """max_depth=5, mean_breadth=3 -> both normalizers saturate -> 10"""
    result = hierarchical_breadth.evaluate(balanced_index(5, 3), settings)
    assert result.components["max_depth"] == 5
    assert result.components["mean_breadth"] == pytest.approx(3.0)
    assert result.components["depth_norm"] == pytest.approx(1.0)
    assert result.components["breadth_norm"] == pytest.approx(1.0)
    assert result.score == pytest.approx(10.0)
