# The Algorithmic Monoculture Paradox: Balancing Individual Benefit and Collective Error in Foundation-Model-Mediated Networks

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python: 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Target Venue: IEEE Access](https://img.shields.io/badge/Manuscript-IEEE%20Access%20(2026)-00629B.svg)](paper/main.tex)

**Author:** [Ashuraj Herode](mailto:herodeashuraj@gmail.com)  
*Department of Computer Engineering, Vidyalankar Institute of Technology, University of Mumbai, Mumbai 400037, India*  
**Co-Author:** Dr. Prakash Parmar (*Department of Computer Engineering, Vidyalankar Institute of Technology, University of Mumbai, Mumbai 400037, India*)

---

## Overview

Centralized foundation models sharply reduce isolated estimation errors, yet can degrade collective intelligence when users pool judgments across social networks. Using a stylized analytical and Monte Carlo model without live large language model queries or human-subject trials, we analyze this **Algorithmic Monoculture Paradox** by embedding correlated algorithmic advice into finite-time DeGroot consensus over 1,000-agent networks across **297,700 simulated trajectory runs**.

Key findings in the revised *IEEE Access* manuscript ([`paper/main.tex`](paper/main.tex)):

1. **Human-Correlation Sign Flip ($\rho_h^* \approx 8.1\%$):** Outcomes flip across a critical human-error correlation threshold ($\rho_h^* \approx 8.085\%$). Under uncorrelated human priors ($\rho_h = 0$), adopting a single strongly correlated model ($\rho_{\mathrm{AI}} = 0.90$) at full reliance amplifies pooled collective squared error by **$54.5\times$** ($0.345 \to 18.816$, matching analytical $54.4\times$) and up to **$79.9\times$** on Watts-Strogatz small-world graphs ($0.236 \to 18.827$). Conversely, across an illustrative positively correlated band ($\rho_h \in [0.10, 0.50]$), optimal reliance pairs a small per-step weight ($\alpha^* = 0.03\text{--}0.09$) with a large cumulative weight (**$55.2\%\text{--}86.0\%$** static; **$82.3\%\text{--}94.6\%$** dynamic), cutting MSE by **$55.2\%\text{--}86.0\%$** under static persistence and **$83.2\%\text{--}95.9\%$** under dynamic updates (where isolated individual error drops $46\times$ to $4.89$). Notably, once $\rho_h \ge 0.20$, pure static AI sits within $1.2\times\text{--}1.4\times$ of the static optimum.
2. **Inside-the-Network Individual vs. Collective Accuracy:** Evaluating AI only against an isolated human ($225.0$ MSE) overlooks peer aggregation. Inside an uncorrelated deliberating group ($\rho_h = 0$), peer pooling already cuts average individual MSE from $225.0$ to **$1.69 \pm 0.01$** ($1.70$ analytical) on Watts-Strogatz, so pure AI reliance raises both individual ($19.37 \pm 0.80$, $20.00$ analytical) and collective ($17.77 \pm 0.80$ in Exp. 2's independent draw, $18.40$ analytical) error by more than $10\times$; under positive correlation ($\rho_h = 0.20$), pairing $\alpha = 0.07$ (nearest grid point to $\alpha^* = 0.072$, $w_{\mathrm{cum}} \approx 89\%$) improves both individual ($4.43 \pm 0.13$, $4.27$ analytical) and collective ($4.40 \pm 0.13$, $4.24$ analytical) error before over-reliance inflates both back toward $18.4$.
3. **Finite-Time Topology Invariance:** Because row-stochastic trust matrices satisfy $\mathbf{W}\mathbf{1} = \mathbf{1}$, homogeneous reliance decouples uniform common-mode advice and systematic bias ($\mu_{\mathrm{AI}}$) identically from topology at every finite round $T$ (30-cell Experiment 1 omnibus goodness-of-fit $\chi^2 = 29.94, \mathrm{df} = 30, p = 0.47$).
4. **Asymptotic Horizon Invariance:** Under task-persistent errors, socially optimal cumulative reliance $w_{\mathrm{cum}}^*$ is asymptotically invariant to deliberation horizon $T$ (varying by $<0.02\%$ across $T \in \{10, 30, 60\}$ at $\rho_h = 0.05$, while per-step $\alpha^*$ scales inversely as $4.73\% \to 1.60\% \to 0.80\%$).
5. **Private-Benchmark Adoption & Epistemic Overshoot ($\mathcal{R}_{\mathrm{overshoot}}$):** Agents importing privately optimal single-user weights overshoot the collective optimum, inflating crowd error by up to **$4.1\times$** at $\rho_h = 0.02$, falling to $1.54\times$ at $\rho_h = 0.10$ and **$1.21\times$** by $\rho_h = 0.20$.
6. **Conditional Oligopoly Trap ($\mathrm{HHI}$ Bound):** When competing AI vendors retain correlated pre-training errors ($\rho_{\mathrm{within}} = 0.90, \rho_{\mathrm{between}} = 0.50$), effective correlation follows $\rho_{\mathrm{eff}} = \rho_{\mathrm{between}} + (\rho_{\mathrm{within}} - \rho_{\mathrm{between}}) p_{\mathrm{same}}$ where $p_{\mathrm{same}} = \frac{N^2 \mathrm{HHI} - N}{N(N-1)} \approx \mathrm{HHI} \equiv \sum_m s_m^2$, yielding bounded error reductions in the large-$N$ limit ($15.20$ for $M=2$, $14.13$ for $M=3$, $13.28$ for $M=5$, bounded below by $12.00$ asymptotically and $12.01$ at $N=1,000$).

---

## Core Simulation Results

### 1. Pooled Results at $\rho_h = 0$ ($N = 1,000, T = 30, K = 1,000$ Trials per Topology)

| Reliance ($\alpha$) | Polyculture ($\rho_{\mathrm{AI}}=0.00$) MSE / Div | Multi-Model ($\rho_{\mathrm{AI}}=0.50$) MSE / Div | Monopoly ($\rho_{\mathrm{AI}}=0.90$) MSE / Div | Theory ($\rho=0.0$ / $0.5$ / $0.9$) |
| :--- | :---: | :---: | :---: | :---: |
| **$0.0$ (WS Small-World)** | $0.236 \pm 0.010$ / $1.468 \pm 0.011$ | *(same $\alpha=0$ control)* | *(same $\alpha=0$ control)* | 0.228 / 0.228 / 0.228 |
| **$0.0$ (ER Random)** | $0.239 \pm 0.010$ / $0.000 \pm 0.000$ | *(same $\alpha=0$ control)* | *(same $\alpha=0$ control)* | 0.229 / 0.229 / 0.229 |
| **$0.0$ (BA Scale-Free)** | $0.561 \pm 0.025$ / $0.000 \pm 0.000$ | *(same $\alpha=0$ control)* | *(same $\alpha=0$ control)* | 0.557 / 0.557 / 0.557 |
| **$0.0$ (Pooled Baseline)** | **$0.345 \pm 0.010$** / **$0.489 \pm 0.013$** | *(same $\alpha=0$ control)* | *(same $\alpha=0$ control)* | **0.338** / **0.338** / **0.338** |
| **$0.1$** | $3.673 \pm 0.003$ / $0.223 \pm 0.000$ | $4.106 \pm 0.046$ / $0.112 \pm 0.000$ | $4.436 \pm 0.065$ / $0.023 \pm 0.000$ | 3.670 / 4.090 / 4.425 |
| **$0.2$** | $3.993 \pm 0.003$ / $0.806 \pm 0.001$ | $4.945 \pm 0.074$ / $0.404 \pm 0.000$ | $5.749 \pm 0.108$ / $0.081 \pm 0.000$ | 3.992 / 4.880 / 5.590 |
| **$0.4$** | $4.003 \pm 0.005$ / $2.868 \pm 0.002$ | $6.168 \pm 0.120$ / $1.435 \pm 0.001$ | $7.935 \pm 0.176$ / $0.287 \pm 0.000$ | 4.004 / 6.002 / 7.600 |
| **$0.6$** | $4.000 \pm 0.006$ / $6.028 \pm 0.005$ | $7.382 \pm 0.168$ / $3.020 \pm 0.002$ | $10.216 \pm 0.237$ / $0.604 \pm 0.000$ | 4.007 / 7.432 / 10.172 |
| **$0.8$** | $4.008 \pm 0.007$ / $10.349 \pm 0.008$ | $9.397 \pm 0.209$ / $5.172 \pm 0.004$ | $13.413 \pm 0.336$ / $1.034 \pm 0.001$ | 4.011 / 9.339 / 13.601 |
| **$1.0$ (Pure AI)** | **$4.021 \pm 0.009$** / **$15.999 \pm 0.013$** | **$12.239 \pm 0.297$** / **$7.992 \pm 0.006$** | **$18.816 \pm 0.462$** / **$1.600 \pm 0.001$** | **4.016** / **12.008** / **18.402** |

### 2. Extended Human Correlation Sweep ($\rho_h \in [0.02, 0.50], \rho_{\mathrm{AI}} = 0.90, T = 30$)

| $\rho_h$ | Unassisted MSE | Dynamic ($\alpha^*$ / $w_{\mathrm{cum}}^*$ / Cut / $\mathcal{R}_{\mathrm{overshoot}}$ (Pure AI)) | Static ($w_{\mathrm{cum}}^*$ Inv.) ($\alpha^*$ / $w_{\mathrm{cum}}^*$ / Cut / $\mathcal{R}_{\mathrm{overshoot}}$ (Pure AI)) |
| :---: | :---: | :---: | :---: |
| **0.02** | 4.72 | `0.024` / `51.1%` / `51.2%` / `1.97x` (`7.98x`) | `0.008` / `20.4%` / `20.4%` / `4.14x` (`4.90x`) |
| **0.05** | 11.47 | `0.041` / `71.1%` / `71.6%` / `1.40x` (`5.66x`) | `0.016` / `38.4%` / `38.4%` / `2.21x` (`2.60x`) |
| **0.10** | 22.71 | `0.056` / `82.3%` / `83.2%` / `1.19x` (`4.81x`) | `0.026` / `55.2%` / `55.2%` / `1.54x` (`1.81x`) |
| **0.20** | 45.18 | `0.072` / `89.5%` / `90.6%` / `1.08x` (`4.34x`) | `0.040` / `71.1%` / `71.1%` / `1.21x` (`1.41x`) |
| **0.35** | 78.90 | `0.085` / `93.1%` / `94.3%` / `1.03x` (`4.11x`) | `0.054` / `81.1%` / `81.1%` / `1.08x` (`1.23x`) |
| **0.50** | 112.61 | `0.093` / `94.6%` / `95.9%` / `1.01x` (`4.00x`) | `0.063` / `86.0%` / `86.0%` / `1.03x` (`1.16x`) |

### 3. Robustness & Structural Extensions
- **Fresh Random Graph Resampling ($K=300$ distinct graphs per cell):** WS (`0.254 ± 0.020` at $\alpha=0.0$; `7.584 ± 0.569` at $\alpha=0.4$; `18.169 ± 1.463` at $\alpha=1.0$), ER (`0.265 ± 0.022`; `7.786 ± 0.577`; `16.872 ± 1.321`), BA (`0.585 ± 0.056` vs. `0.561` Exp. 1 control; `7.350 ± 0.509`; `15.711 ± 1.240` vs. `19.601`) closely track fixed-seed analytical predictions.
- **Multinomial Vendor Assignment MC ($K=1,000$):** Equal Duopoly (`15.44 ± 0.66` vs. `15.20`), Equal Triopoly (`14.21 ± 0.60` vs. `14.14`), Asymmetric Triopoly 60/25/15 (`14.64 ± 0.65` vs. `14.85`), Equal 5-Vendor (`12.98 ± 0.57` vs. `13.29`).
- **AR(1) Temporal Persistence ($\alpha=0.10, \rho_h=0, K=500$):** Bridges cleanly between dynamic ($\phi=0$: `4.39 ± 0.17`) and static ($\phi=1$: `16.85 ± 1.00`), passing `5.80 ± 0.30` ($\phi=0.50$), `7.94 ± 0.49` ($\phi=0.80$), and `12.56 ± 0.71` ($\phi=0.95$).
- **Heavy-Tailed Noise & Across-Agent Median Aggregation ($K=2,000$):** Taking the median across $N=1,000$ agents per trial and then finite-variance Median Squared Error (`MedSE`) across $K=2,000$ trials at $\alpha=1.0, \rho_{\mathrm{AI}}=0.90$ confirms common-mode shocks pass straight through medians (`8.02 ± 0.45` Gaussian MedSE vs. `6.28 ± 0.28` Student-$t_4$ MedSE, vs. only `~0.104` analytically for an unassisted Gaussian WS crowd).

---

## Repository Structure

```text
├── reproduce_all.py                  # Full 297,700-run simulation & 6-figure generator (--figs-only supported)
├── verify_analytical_claims.py       # Verifies ~35 closed-form analytical thresholds, bounds, and HHI/isolated optima
├── IEEE_Access_Submission_Package.zip# Clean 55-file upload bundle for Overleaf / IEEE PDF eXpress
├── data/
│   └── master_simulation_summary.json# Complete Monte Carlo + closed-form numerical summary
├── figures/                          # High-resolution grayscale-safe Figures 1–6 (PNG)
├── paper/                            # IEEE Access manuscript LaTeX sources (main.tex, access.tex, sections/, cls/fonts, references.bib)
├── src/
│   ├── agents.py                     # Agent advice generation and belief state
│   ├── metrics.py                    # Krogh-Vedelsby / Page decomposition metrics
│   └── networks.py                   # WS, ER, BA graphs and lazy random-walk DeGroot W
├── tests/
│   └── test_math.py                  # Exact analytical identities, AR(1) bounds, and HHI unit tests
├── requirements.txt                  # Pinned environment dependencies (Python 3.12+, tested on 3.14.7, NumPy 2.5.4, SciPy 1.18.1, NetworkX 3.7)
└── LICENSE                           # MIT License
```

---

## Reproduction & Verification

1. **Install exact dependencies (Python 3.12+):**
   ```bash
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Run mathematical unit tests:**
   ```bash
   python tests/test_math.py
   ```
3. **Verify closed-form analytical claims (~15 seconds):**
   ```bash
   python verify_analytical_claims.py
   ```
4. **Run full 297,700-run Monte Carlo suite (~4–15 minutes depending on hardware) and regenerate Figures 1–6:**
   ```bash
   python reproduce_all.py
   ```
   To regenerate only the 6 manuscript figures from `data/master_simulation_summary.json` (~10 seconds):
   ```bash
   python reproduce_all.py --figs-only
   ```
5. **Compile the *IEEE Access* manuscript:**
   Upload [`IEEE_Access_Submission_Package.zip`](IEEE_Access_Submission_Package.zip) to Overleaf (with `main.tex` as main document, compiler `pdfLaTeX`), or compile locally inside `paper/` via:
   ```bash
   cd paper && pdflatex main.tex && pdflatex main.tex
   ```

---

## Citation

```bibtex
@article{herode2026algorithmic,
  title={The Algorithmic Monoculture Paradox: Balancing Individual Benefit and Collective Error in Foundation-Model-Mediated Networks},
  author={Herode, Ashuraj and Parmar, Prakash},
  journal={IEEE Access (Submitted)},
  year={2026},
  url={https://github.com/Ashuraj-Herode22/algorithmic-monoculture-sim}
}
```
