"""The library of named definitions for the point-particle world.

Every entry is data (`phi.ir.definitions.Definition`): typed parameters, the
fields it places in the world as IR expressions in X and T, and the kernel
coupling. The constructors below just instantiate these definitions, so a
user-written definition is exactly as first-class as a built-in one.
"""

from __future__ import annotations

from fractions import Fraction

from phi.core.description import Description
from phi.core.units import (
    ACCELERATION,
    CHARGE,
    ELECTRIC_POTENTIAL,
    LENGTH,
    MAGNETIC_FIELD,
    MAGNETIC_FLUX,
    MASS,
    TIME,
    VELOCITY,
    Quantity,
)
from phi.ir import expr as E
from phi.ir.definitions import INTERACTIONS, Definition, ParamSpec
from phi.ir.expr import ORIGIN, PI, X

_half = E.num(Fraction(1, 2))
_p = E.param


def _r() -> E.Node:
    return X - ORIGIN


LIBRARY: dict[str, Definition] = {}


def define(d: Definition) -> Definition:
    LIBRARY[d.name] = d
    return d


define(Definition(
    "UniformGravity", "A uniform gravitational field g. Its potential Φ_g = −g·(X − O) depends on the frame origin.",
    (ParamSpec("g", "vector", ACCELERATION),),
    (("Phi_g", -_p("g").dot(_r())),),
    "gravitational", label="uniform gravity",
))
define(Definition(
    "NewtonianGravity", "The gravitational field of a point mass at c: Φ_g = −GM / |X − c|.",
    (ParamSpec("GM", "scalar", LENGTH**3 / TIME**2, positive=True), ParamSpec("c", "point", LENGTH)),
    (("Phi_g", -_p("GM") / (X - _p("c")).norm()),),
    "gravitational", label="Newtonian gravity",
))
define(Definition(
    "HarmonicTrap", "An isotropic harmonic trap centred at x0: U = ½ k |X − x0|².",
    (ParamSpec("k", "scalar", MASS / TIME**2), ParamSpec("x0", "point", LENGTH)),
    (("U", _half * _p("k") * (X - _p("x0")).dot(X - _p("x0"))),),
    "potential", label="harmonic trap",
))
define(Definition(
    "UniformElectric", "A uniform electric field E, as φ = −E·(X − O), A = 0.",
    (ParamSpec("E", "vector", ELECTRIC_POTENTIAL / LENGTH),),
    (("phi", -_p("E").dot(_r())),),
    "electromagnetic", gauge="standard", label="uniform electric field",
))
define(Definition(
    "UniformMagnetic", "A uniform magnetic field B in 3D, symmetric gauge: A = ½ B × (X − O).",
    (ParamSpec("B", "vector", MAGNETIC_FIELD),),
    (("A", _half * _p("B").cross(_r())),),
    "electromagnetic", gauge="symmetric", label="uniform magnetic field",
))
define(Definition(
    "UniformMagnetic2D", "A uniform magnetic field B out of the plane, symmetric gauge: A = ½ B perp(X − O).",
    (ParamSpec("B", "scalar", MAGNETIC_FIELD),),
    (("A", _half * _p("B") * E.perp(_r())),),
    "electromagnetic", gauge="symmetric", label="uniform magnetic field",
))
_d = X - _p("x0")
define(Definition(
    "FluxTube2D", "A thin solenoid at x0 carrying flux Φ: A = Φ/(2π|X − x0|²) perp(X − x0); B = 0 off the tube.",
    (ParamSpec("Phi", "scalar", MAGNETIC_FLUX), ParamSpec("x0", "point", LENGTH)),
    (("A", _p("Phi") / (E.num(2) * PI * _d.dot(_d)) * E.perp(_d)),),
    "electromagnetic", gauge="azimuthal", label="flux tube",
))
define(Definition(
    "FluxTube3D", "A thin solenoid along z through x0 carrying flux Φ; B = 0 off the tube.",
    (ParamSpec("Phi", "scalar", MAGNETIC_FLUX), ParamSpec("x0", "point", LENGTH)),
    (("A", _p("Phi") / (E.num(2) * PI * (_d[0] ** 2 + _d[1] ** 2)) * E.vec(-_d[1], _d[0], E.num(0) * _d[2])),),
    "electromagnetic", gauge="azimuthal", label="flux tube",
))
define(Definition(
    "Medium", "A medium at rest producing linear drag with coefficient γ: Q = −γ v.",
    (ParamSpec("gamma", "scalar", MASS / TIME, positive=True),),
    (),
    "drag", label="medium",
))
define(Definition(
    "MovingMedium", "A medium moving with uniform velocity u: Q = −γ (v − u). Its velocity picks out a rest frame.",
    (ParamSpec("gamma", "scalar", MASS / TIME, positive=True), ParamSpec("u", "vector", VELOCITY)),
    (("u", _p("u")),),
    "drag", label="medium",
))


# Interactions between particles. A sourced one declares the static field equation
#   (−∇² + mu²) u = kappa · (density of mass or charge),
# and its pair potential is derived with the Green's function; `ref` is the distance
# where the potential is set to zero, needed in 2D and without effect on the forces.
_sep = (X - E.Y).norm()
_G3 = LENGTH**3 / MASS / TIME**2
_EPS3 = CHARGE**2 * TIME**2 / MASS / LENGTH**3
define(Definition(
    "NewtonianInteraction", "Mutual Newtonian gravity in 3D: ∇²Φ_g = 4πG ρ_m.",
    (ParamSpec("G", "scalar", _G3, positive=True),),
    (("kappa", -E.num(4) * PI * _p("G")),),
    "sourced_mass", label="mutual gravity",
))
define(Definition(
    "NewtonianInteraction2D", "Mutual gravity in the plane: ∇²Φ_g = 4πG ρ_m, a logarithmic potential.",
    (ParamSpec("G", "scalar", _G3 / LENGTH, positive=True), ParamSpec("r0", "scalar", LENGTH, positive=True)),
    (("kappa", -E.num(4) * PI * _p("G")), ("ref", _p("r0"))),
    "sourced_mass", label="mutual gravity",
))
define(Definition(
    "CoulombInteraction", "Electrostatics of the charges in 3D: −∇²φ = ρ_e / ε₀.",
    (ParamSpec("eps0", "scalar", _EPS3, positive=True),),
    (("kappa", E.num(1) / _p("eps0")),),
    "sourced_charge", label="Coulomb interaction",
))
define(Definition(
    "CoulombInteraction2D", "Electrostatics in the plane: −∇²φ = ρ_e / ε₀, a logarithmic potential.",
    (ParamSpec("eps0", "scalar", _EPS3 * LENGTH, positive=True), ParamSpec("r0", "scalar", LENGTH, positive=True)),
    (("kappa", E.num(1) / _p("eps0")), ("ref", _p("r0"))),
    "sourced_charge", label="Coulomb interaction",
))
define(Definition(
    "ScreenedCoulombInteraction", "Coulomb interaction screened over a length λ: (−∇² + 1/λ²) φ = ρ_e / ε₀.",
    (ParamSpec("eps0", "scalar", _EPS3, positive=True), ParamSpec("lam", "scalar", LENGTH, positive=True)),
    (("kappa", E.num(1) / _p("eps0")), ("mu", E.num(1) / _p("lam"))),
    "sourced_charge", label="screened Coulomb interaction",
))
define(Definition(
    "SpringInteraction", "A spring of rest length L0 between every two particles: U = ½ k (|X − Y| − L0)².",
    (ParamSpec("k", "scalar", MASS / TIME**2), ParamSpec("L0", "scalar", LENGTH)),
    (("U", _half * _p("k") * (_sep - _p("L0")) ** 2),),
    "pair", label="spring",
))
define(Definition(
    "LennardJonesInteraction", "U = 4ε((σ/r)¹² − (σ/r)⁶), with r = |X − Y|.",
    (ParamSpec("eps", "scalar", MASS * LENGTH**2 / TIME**2, positive=True),
     ParamSpec("sigma", "scalar", LENGTH, positive=True)),
    (("U", E.num(4) * _p("eps") * ((_p("sigma") / _sep) ** 12 - (_p("sigma") / _sep) ** 6)),),
    "pair", label="Lennard-Jones interaction",
))


def instantiate(definition: str | Definition, **args: Quantity):
    """Create the field described by a definition: a library name, or any `Definition` object.

    A user-written definition is instantiated exactly like a built-in one; no
    code changes are needed to add new physics of this kind.
    """
    from phi.particle.fields import GAUGE, Field

    d = LIBRARY[definition] if isinstance(definition, str) else definition
    name = d.name
    for spec in d.params:
        if spec.name not in args:
            raise ValueError(f"{name} needs parameter {spec.name!r}.")
        spec.check(args[spec.name])
    extra = set(args) - {s.name for s in d.params}
    if extra:
        raise ValueError(f"{name} has no parameters {sorted(extra)}.")
    if d.coupling in INTERACTIONS:
        from phi.system.interactions import Interaction

        return Interaction(d.label or d.name, d.name, d.coupling, args, d.field_map(),
                           positive=frozenset(s.name for s in d.params if s.positive))
    return Field(
        d.label or d.name, d.name, d.coupling, args, d.field_map(),
        points=frozenset(s.name for s in d.params if s.kind == "point"),
        positive=frozenset(s.name for s in d.params if s.positive),
        gauge=Description(GAUGE, d.gauge) if d.gauge else None,
    )


# ----------------------------------------------------------------------
# Constructors
# ----------------------------------------------------------------------


def UniformGravity(g: Quantity):
    """A uniform gravitational field g."""
    return instantiate("UniformGravity", g=g)


def NewtonianGravity(GM: Quantity, center: Quantity):
    """The field of a point mass at `center`."""
    return instantiate("NewtonianGravity", GM=GM, c=center)


def HarmonicTrap(k: Quantity, center: Quantity):
    """An isotropic harmonic trap."""
    return instantiate("HarmonicTrap", k=k, x0=center)


def UniformElectric(E_field: Quantity):
    """A uniform electric field."""
    return instantiate("UniformElectric", E=E_field)


def UniformMagnetic(B: Quantity):
    """A uniform magnetic field: a vector in 3D, a scalar (out of plane) in 2D."""
    return instantiate("UniformMagnetic2D" if B.shape == () else "UniformMagnetic", B=B)


def FluxTube(flux: Quantity, center: Quantity):
    """A thin solenoid carrying flux Φ through `center` (a point in 2D, a line along z in 3D)."""
    if center.shape not in ((2,), (3,)):
        raise ValueError("A flux tube needs a 2D or 3D world.")
    return instantiate("FluxTube2D" if center.shape == (2,) else "FluxTube3D", Phi=flux, x0=center)


def Medium(gamma: Quantity, velocity: Quantity | None = None):
    """A medium producing linear drag; moving with `velocity` if given."""
    if velocity is None:
        return instantiate("Medium", gamma=gamma)
    return instantiate("MovingMedium", gamma=gamma, u=velocity)
