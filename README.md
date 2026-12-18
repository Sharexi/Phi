# Phi

**Phi** is a physics-native programming framework designed for **AI + Physics**: Physics-Informed Neural Networks (PINNs), Neural Operators, and native multimodal physics tokenization.

## Vision

Declare a physical system once using a clean Python eDSL, validate it through a canonical **Physics Intermediate Representation (`PhiIR`)**, and compile it to:

- **Unified Multimodal Physics Tokens (`PhiTok`)** — cross-referenced symbolic laws, units, boundaries, and spatiotemporal field states.
- **Differentiable PINN / Neural Operator Losses** — PyTorch & JAX adapters.
- **Reference PDE Solvers** — synthetic trajectory generation for physics foundation models.

## Quickstart (Development)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

### Milestone 1: Geometry & Domains (`phi/geometry/`)

Run tests one challenge at a time as you build each geometric entity:

```powershell
pytest -k TestInterval
pytest -k TestBox2D
pytest -k TestDisk
pytest -k TestCSGDifference
```

Preview your 2D domains in the terminal:

```powershell
python examples/preview_geometry.py
```
