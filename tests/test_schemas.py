"""Unit tests for Competency Pack, Dimension, and Indicator schemas."""

import pytest
from pydantic import ValidationError

from competence_engine.schemas.framework import CompetencyPack, Dimension, Indicator


def test_valid_competency_pack() -> None:
    pack = CompetencyPack(
        id="test_pack",
        name="Test Framework",
        description="A framework for testing",
        opening_question="Describe a scenario...",
        max_question_budget=3,
        dimensions=[
            Dimension(
                id="dim1",
                name="Dimension 1",
                weight=0.5,
                description="Dim 1 desc",
                indicators=[Indicator(id="IND-01", description="Ind 1", required=True)],
            ),
            Dimension(
                id="dim2",
                name="Dimension 2",
                weight=0.5,
                description="Dim 2 desc",
                indicators=[Indicator(id="IND-02", description="Ind 2", required=True)],
            ),
        ],
    )
    assert pack.id == "test_pack"
    assert sum(d.weight for d in pack.dimensions) == 1.0


def test_invalid_weights_sum() -> None:
    with pytest.raises(ValidationError, match="Total dimension weights must sum to 1.0"):
        CompetencyPack(
            id="bad_weights",
            name="Bad Weights",
            description="Invalid weights",
            opening_question="Question?",
            dimensions=[
                Dimension(
                    id="dim1",
                    name="Dim 1",
                    weight=0.4,
                    description="desc",
                    indicators=[Indicator(id="IND-01", description="desc", required=True)],
                ),
            ],
        )


def test_duplicate_dimension_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate dimension IDs"):
        CompetencyPack(
            id="dup_dims",
            name="Duplicate Dimensions",
            description="Invalid",
            opening_question="Question?",
            dimensions=[
                Dimension(
                    id="dim1",
                    name="Dim 1",
                    weight=0.5,
                    description="desc",
                    indicators=[Indicator(id="IND-01", description="desc", required=True)],
                ),
                Dimension(
                    id="dim1",
                    name="Dim 1 Duplicated",
                    weight=0.5,
                    description="desc",
                    indicators=[Indicator(id="IND-02", description="desc", required=True)],
                ),
            ],
        )


def test_duplicate_indicator_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate indicator IDs"):
        CompetencyPack(
            id="dup_inds",
            name="Duplicate Indicators",
            description="Invalid",
            opening_question="Question?",
            dimensions=[
                Dimension(
                    id="dim1",
                    name="Dim 1",
                    weight=1.0,
                    description="desc",
                    indicators=[
                        Indicator(id="IND-01", description="desc 1", required=True),
                        Indicator(id="IND-01", description="desc 2", required=True),
                    ],
                ),
            ],
        )
