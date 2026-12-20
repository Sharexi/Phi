"""The Whitney map: from cochains back to piecewise-smooth forms.

The lowest-order Whitney 1-form on a simplex with barycentric coordinates λᵢ
is

    W(ω) = Σ_{i<j} ω_ij (λᵢ dλⱼ − λⱼ dλᵢ)

It is the inverse direction of the de Rham map (integrating W(ω) over the edge
ij gives back ω_ij) and it commutes with d. Turning the 1-form into a vector
field uses the metric of the embedding (the musical isomorphism ♯), so this is
the first place in `phi.topology` where geometry enters.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sps

from phi.topology.chains import Cochain
from phi.topology.mesh import Mesh


def barycentric_gradients(points: np.ndarray) -> np.ndarray:
    """Gradients of the barycentric coordinates of one simplex.

    Args:
        points: Vertex positions, shape (k+1, d), with k ≤ d.

    Returns:
        Shape (k+1, d): row i is ∇λᵢ, tangent to the simplex.
    """
    E = (points[1:] - points[0]).T  # (d, k)
    G = np.linalg.pinv(E)  # (k, d): rows are ∇λ₁..∇λₖ
    return np.vstack([-G.sum(axis=0), G])


def whitney_field(mesh: Mesh, cochain: Cochain, world: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the Whitney vector field of a 1-cochain at the centroid of every top simplex.

    Returns:
        (centroids, vectors), each of shape (number of top simplices, ambient dim).
        In 2D and on surfaces the top simplices are triangles.
    """
    if cochain.k != 1 or cochain.complex is not mesh.complex:
        raise ValueError("whitney_field needs a 1-cochain on the mesh's complex.")
    X = mesh.complex
    if X.dim < 2:
        raise ValueError("The Whitney field needs simplices of dimension ≥ 2.")
    pts = mesh.world_vertices if world else mesh.vertices
    tops = X.simplices(X.dim)
    n = X.dim + 1
    centroids = np.empty((len(tops), pts.shape[1]))
    vectors = np.empty_like(centroids)
    for t, s in enumerate(tops):
        P = pts[list(s)]
        grads = barycentric_gradients(P)
        v = np.zeros(pts.shape[1])
        for i in range(n):
            for j in range(i + 1, n):
                _, e = X.index((s[i], s[j]))
                # At the centroid λᵢ = λⱼ = 1/n.
                v += cochain.values[e] * (grads[j] - grads[i]) / n
        centroids[t] = P.mean(axis=0)
        vectors[t] = v
    return centroids, vectors


def de_rham_1(mesh: Mesh, field, world: bool = True, samples: int = 8) -> Cochain:
    """The de Rham map for 1-forms: integrate a vector field along every edge.

    Args:
        field: Callable taking points of shape (m, d) and returning vectors (m, d).
        samples: Gauss–Legendre points per edge.
    """
    X = mesh.complex
    pts = mesh.world_vertices if world else mesh.vertices
    s, w = np.polynomial.legendre.leggauss(samples)
    s, w = 0.5 * (s + 1.0), 0.5 * w
    values = np.empty(X.count(1))
    for e, (a, b) in enumerate(X.simplices(1)):
        p, q = pts[a], pts[b]
        xs = p + np.outer(s, q - p)
        values[e] = float(w @ (np.asarray(field(xs)) @ (q - p)))
    return Cochain(X, 1, values)



def hodge_star_1(mesh: Mesh) -> np.ndarray:
    """The diagonal Hodge star on 1-cochains of a triangle mesh (barycentric dual).

    ⋆₁ on edge e is |dual edge| / |e|, where the dual edge runs from the
    centroid of each adjacent triangle to the midpoint of e. This is where
    the metric enters the inner product of 1-forms: ⟨ω, η⟩ = Σₑ ⋆₁(e) ωₑ ηₑ.

    The barycentric dual is used instead of the circumcentric one (cotangent
    weights) because it is strictly positive on every mesh; the cotangent
    weight vanishes on, for example, the diagonal of any cyclic quadrilateral.

    A diagonal star is only first-order accurate on well-shaped, symmetric
    meshes. On skewed meshes (e.g. every cell cut along the same diagonal) it
    biases harmonic forms by a non-vanishing amount. Prefer `whitney_mass_1`,
    which is consistent on any mesh.
    """
    X = mesh.complex
    if X.dim != 2:
        raise ValueError("hodge_star_1 needs a triangle mesh.")
    pts = mesh.vertices
    star = np.zeros(X.count(1))
    for tri in X.simplices(2):
        centroid = pts[list(tri)].mean(axis=0)
        for a, b in ((tri[0], tri[1]), (tri[0], tri[2]), (tri[1], tri[2])):
            _, e = X.index((a, b))
            star[e] += np.linalg.norm(centroid - 0.5 * (pts[a] + pts[b]))
    lengths = np.array([np.linalg.norm(pts[b] - pts[a]) for a, b in X.simplices(1)])
    return star / lengths


def whitney_mass_1(mesh: Mesh) -> sps.csr_matrix:
    """The Galerkin mass matrix of Whitney 1-forms: M[e, f] = ∫ W_e · W_f.

    This is the consistent metric inner product on 1-cochains of a triangle
    mesh (finite element exterior calculus). It is symmetric positive definite
    on any non-degenerate mesh, whatever its shape, unlike diagonal Hodge stars.
    Also d₀ᵀ M d₀ is the standard P1 finite-element Laplacian.
    """
    X = mesh.complex
    if X.dim != 2:
        raise ValueError("whitney_mass_1 needs a triangle mesh.")
    pts = mesh.vertices
    rows, cols, vals = [], [], []
    local_edges = ((0, 1), (0, 2), (1, 2))
    for tri in X.simplices(2):
        P = pts[list(tri)]
        g = barycentric_gradients(P)
        E = (P[1:] - P[0]).T
        area = 0.5 * np.sqrt(max(np.linalg.det(E.T @ E), 0.0))
        lam = lambda a, b: area / 12.0 * (2.0 if a == b else 1.0)  # ∫ λa λb
        ids = [X.index((tri[i], tri[j]))[1] for i, j in local_edges]
        for (i, j), ei in zip(local_edges, ids):
            for (k, l), ek in zip(local_edges, ids):
                m = (lam(i, k) * g[j] @ g[l] - lam(i, l) * g[j] @ g[k]
                     - lam(j, k) * g[i] @ g[l] + lam(j, l) * g[i] @ g[k])
                rows.append(ei)
                cols.append(ek)
                vals.append(m)
    n = X.count(1)
    return sps.csr_matrix((vals, (rows, cols)), shape=(n, n))
