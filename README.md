# One-loop corrections to h → b b̄ in the Bestest Little Higgs Model, with couplings to all orders in v/f

Code and data accompanying the paper

> T. Cisneros-Pérez, *One-loop corrections to h⁰ → b b̄ in the Bestest Little Higgs Model with couplings to all orders in v/f* (in preparation).

The calculation is done in the gaugeless limit, with the scalar σ propagating (λ₅₆ = λ₆₅ = λ₀), in an on-shell scheme with G_F as input and on-shell mixing angles α, β. The small residual UV pole is absorbed into an MS-bar coefficient at μ = f.

## Contents

| Directory | Contents |
|---|---|
| `python/` | Numerical engine. It builds Σ and Δ with exact vacuum expectation values as truncated power series in the 18 scalar fluctuations. It then constructs the potential (including the radiative terms in gauge-invariant form), the field-space metric and the Yukawa matrices; solves the tadpole and calibration conditions; diagonalizes the scalar and quark sectors; checks the Goldstone-boson Ward identities; computes the UV pole; and exports the Feynman rules. |
| `mathematica/` | One-loop calculation (`vertices_gaugeless_v10.m`, requires FeynCalc), the benchmark definition (`punto_referencia.m`), and the exported Feynman rules for 19 values of f (`reglas_v10/reglas_f<f>.m`). |
| `results/` | Numerical results used in the paper: `datos_v10.py` (all orders in v/f) and `datos_v9.py` (couplings truncated at O(v²/f²), for comparison). |
| `figures/` | Script and output for the figure Δκ_b(f). |

Main Python modules:

| File | Purpose |
|---|---|
| `serie.py` | Truncated multivariate power series (matrix exponentials, products, derivatives). |
| `motor.py` | Lagrangian of the benchmark, Σ, Δ, potential, field-space metric, Yukawas, mass basis, v_W, calibration (`calibra`). |
| `invariantes.py` | Gauge-invariant radiative terms: Σ N_ab² (Tr M_V⁴), Tr\|[T_R³, Σ]\|², Σ₅₅. |
| `modelo_num.py` | Couplings in the mass basis (trilinear, quartic, Yukawa with up to three scalars). |
| `sigma_num.py` | Complete one-loop scalar self-energies Σ_ij(p²). |
| `goldstone.py` | Check of the Goldstone-boson Ward identities. |
| `polo_todo.py` | UV pole of Δκ_b and tree-level coefficients c_v, c_f, c_β. |
| `exporta_v10.py` | Export of the Feynman rules to Mathematica. |
| `relee_v10.py` | Re-reads the exported rules and recomputes the pole (consistency check). |
| `polos_vertice.py`, `polos_neutros.py` (+ `*.pkl`) | Generic UV-pole formulas per topology. They also contain the O(v²/f²) truncated rules used for comparison. |

## Requirements

- Python ≥ 3.10 with `numpy`, `scipy`, `sympy`, `mpmath`, `matplotlib` (`pip install -r requirements.txt`).
- Mathematica with FeynCalc (only for the one-loop finite parts). Versions used for the paper: Mathematica X.Y, FeynCalc X.Y (fill in).

## Reproducing the results

Goldstone-boson Ward identities (about 10 s per value of f):

```bash
cd python
python3 goldstone.py 1650
```

UV pole from the exported rules (benchmark f = 1650 GeV; it should print `P_A = +0.04372077`):

```bash
cd python
python3 relee_v10.py
```

Regenerate the Feynman rules for all values of f:

```bash
cd python
python3 exporta_v10.py
```

One-loop finite parts (Table II of the paper). In Mathematica:

```mathematica
Get["<path>/mathematica/vertices_gaugeless_v10.m"]
```

The first run generates `topologias_genericas_v6.mx` (generic topologies reduced with FeynCalc); later runs read it.

Figure:

```bash
cd figures
python3 make_figure.py
```

## Benchmark

β = 1.30 (tan β = 3.6), y₁ = 0.99, y₂ = 0.70, F = 5 TeV, m_η⁰ = m₄ = 500 GeV, m_φ = 1.5 TeV, m_A⁰ = 1 TeV.
At each f, (v, y₃, y_b, λ₀, m₅₆²) are fixed by v_W = 246.22 GeV, m_t = 172.5 GeV, m_b = 4.18 GeV, m_h = 125.1 GeV and m_A = 1 TeV.

## Notes

Comments in the source code are in Spanish.

## Citation

If you use this code, please cite the paper above and this repository (see `CITATION.cff`).

## License

MIT (see `LICENSE`).
