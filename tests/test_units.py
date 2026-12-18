"""Tests for dimensions, quantities and symbolic dimensional analysis."""

from __future__ import annotations

from fractions import Fraction

import pytest
import sympy as sp

from phi.core.units import (
    ACCELERATION,
    DIMENSIONLESS,
    ENERGY,
    FORCE,
    LENGTH,
    MAGNETIC_FIELD,
    MASS,
    TIME,
    Dimension,
    DimensionError,
    Q,
    dimension_of,
    parse_unit,
)


class TestDimension:
    def test_algebra(self) -> None:
        assert MASS * LENGTH / TIME**2 == FORCE
        assert (LENGTH ** Fraction(-3, 2)).exponents[0] == Fraction(-3, 2)
        assert (FORCE / FORCE).is_dimensionless

    def test_parse_units(self) -> None:
        assert parse_unit("kg*m/s^2") == FORCE
        assert parse_unit("N") == FORCE
        assert parse_unit("J") == ENERGY
        assert parse_unit("m^3/(kg*s^2)") == LENGTH**3 / (MASS * TIME**2)
        assert parse_unit("T") == MAGNETIC_FIELD
        assert parse_unit("1") == DIMENSIONLESS

    def test_unknown_unit_is_refused(self) -> None:
        with pytest.raises(ValueError):
            parse_unit("furlong")

    def test_quantity(self) -> None:
        g = Q([0, 0, -9.81], "m/s^2")
        assert g.dimension == ACCELERATION
        assert g.shape == (3,)


class TestDimensionInference:
    x, t, m, k = sp.symbols("x t m k")
    dims = {
        x: LENGTH,
        t: TIME,
        m: MASS,
        k: MASS / TIME**2,
    }

    def test_spring_energy(self) -> None:
        assert dimension_of(sp.Rational(1, 2) * self.k * self.x**2, self.dims) == ENERGY

    def test_adding_different_dimensions_fails_and_names_terms(self) -> None:
        with pytest.raises(DimensionError, match="Cannot add"):
            dimension_of(self.x + self.t, self.dims)

    def test_transcendental_functions_need_dimensionless_arguments(self) -> None:
        with pytest.raises(DimensionError, match="dimensionless"):
            dimension_of(sp.sin(self.x), self.dims)
        omega = sp.sqrt(self.k / self.m)
        assert dimension_of(sp.cos(omega * self.t), self.dims).is_dimensionless

    def test_derivatives(self) -> None:
        expr = sp.Derivative(self.x * self.t, self.t, 2)
        assert dimension_of(expr, self.dims) == LENGTH / TIME

    def test_undeclared_symbol_fails(self) -> None:
        with pytest.raises(DimensionError, match="no declared dimension"):
            dimension_of(sp.Symbol("y"), self.dims)

    def test_matrix_components_must_agree(self) -> None:
        assert dimension_of(sp.Matrix([self.x, 2 * self.x]), self.dims) == LENGTH
        with pytest.raises(DimensionError):
            dimension_of(sp.Matrix([self.x, self.t]), self.dims)

    def test_fractional_powers(self) -> None:
        assert dimension_of(sp.sqrt(self.x), self.dims) == LENGTH ** Fraction(1, 2)
        assert Dimension.of(L=-1.5) == LENGTH ** Fraction(-3, 2)
