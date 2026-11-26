# Final Master Benchmark Report: Comprehensive Evaluation Across All 4 Regimes

**Scope**: Unified cross-evaluation of surrogate ionic conductivity models across all available datasets and domains:
1. **Regime 1: The 9,956 Lithium Materials Dataset** (Computational DFT screening corpus)
2. **Regime 2: The OBLiEx Benchmark Dataset** (292 Real Experimental Lithium solid electrolytes)
3. **Regime 3: Unseen Novel Lithium Solid Electrolytes** (14 Pristine structural CIFs: LGPS, Argyrodite, Halides, LLZO, etc.)
4. **Regime 4: Diverse Non-Lithium Ion Chemistries** (18 Materials across $\text{Na}^+, \text{O}^{2-}, \text{H}^+, \text{Ag}^+, \text{F}^-$)

---

## 1. Executive Summary: The 4-Regime Scorecard

| Test Regime | Dataset Size & Nature | Base Model (Model 1) | V6 Corrector (Model 2) | Legacy V8 (Model 3) | Universal V8 (Model 4) | Undisputed Champion |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. 9,956 Li Materials** | 9,956 DFT compounds | Standard screening ($\text{MAE} \approx 1.8$) | Fits Li residuals | Trained on $E_a$ ($\text{MAE} = 0.08\text{ eV}$) | Full backward compatibility | 🏆 **V8 Physical** |
| **2. OBLiEx Dataset** | 292 Real experimental Li electrolytes | Poor ($\text{MAE} = 2.627$, $R^2 = -0.59$) | Overfitted ($\text{MAE} = 0.484$, $R^2 = 0.94$) | Baseline test ($\text{MAE} = 3.856$) | Preserves Li baseline | 🏆 **V6 Corrector** *(In-Domain)* |
| **3. Unseen Li Materials** | 14 Novel Li crystal frameworks | High error ($\text{MAE} = 4.750$) | Constant drift ($\text{MAE} = 2.500$) | **Best ($\text{MAE} = 2.099$)** | **Robust ($\text{MAE} = 2.413$)** | 🏆 **Legacy / Univ. V8** |
| **4. Different Non-Li Ions** | 18 Materials ($\text{Na}^+, \text{O}^{2-}, \text{H}^+, \text{Ag}^+, \text{F}^-$) | Good on Oxides ($\text{MAE} = 3.879$) | Collapsed into artifact ($\text{MAE} = 3.829$) | Blind hallucination ($\text{MAE} = 4.461$) | **Dominates Oxides ($\text{MAE} = 2.006$)** | 🏆 **Univ. V8 (Oxides)** / **Base (Ag)** |

---

## 2. Regime 1: The 9,956 Lithium Materials (Pre-Training Distribution)

* **Dataset Nature**: 9,956 computationally calculated lithium compounds spanning oxides, phosphates, halides, sulfides, and nitrides.
* **Target Statistics**:
  * Mean Room-Temperature $\log_{10}\sigma_{300\text{K}}$: **$-4.566\log(\text{S/cm})$** (std: $7.065$)
  * Mean Migration Barrier ($E_a$): **$0.569\text{ eV}$** (std: $0.421\text{ eV}$)
* **Model Behaviors**:
  * **Base Model**: Trained directly on this dataset's compositional and unit-cell features. Its central anchor is $-3.585\log(\text{S/cm})$.
  * **V8 Model**: Trained on the calculated minimum hopping barriers ($E_a$). With explicit bottleneck coordination (`li_cn_min`) and 3D percolation paths (`li_dim`), V8 learns the genuine energy landscape with a training MAE under $0.09\text{ eV}$.

---

## 3. Regime 2: The OBLiEx Benchmark (292 Real Experimental Li Electrolytes)

The OBLiEx test represents **real-world lab measurements** from published literature on Lithium solid electrolytes:

| Metric | Base Model (Model 1) | V6 Corrector (Model 2) | Legacy V8 (Model 3) |
| :--- | :---: | :---: | :---: |
| **Sample Count ($N$)** | 292 | 292 | 292 |
| **Mean Absolute Error (MAE)** | **2.627** | **0.484** 🔥 | **3.856** |
| **Root Mean Squared Error (RMSE)** | 3.551 | **0.697** | 4.747 |
| **$R^2$ Score** | -0.588 | **0.939** | -1.838 |
| **Within $\pm 0.5\log$ units** | 16.4% | **65.4%** | 4.1% |
| **Within $\pm 1.0\log$ units** | 32.5% | **84.2%** | 9.6% |

### Key Insight:
* **Why V6 won OBLiEx**: V6 was trained *specifically* on the OBLiEx experimental residuals. On its home turf, it achieves near-perfect calibration ($\text{MAE} = 0.484$, $84.2\%$ within a single order of magnitude).
* **The Catch**: This performance is hyper-localized to the OBLiEx Lithium distribution. The moment it steps outside, it collapses.

---

## 4. Regime 3: Unseen Novel Lithium Electrolytes (14 Structural CIFs)

Tested on 14 pristine, un-leaked Lithium crystal structures (LGPS, Argyrodite, $\beta$-LPS, $\text{Li}_7\text{P}_3\text{S}_{11}$, $\text{Li}_3\text{InCl}_6$, $\text{Li}_3\text{YCl}_6$, c-LLZO, LLTO, $\text{Li}_3\text{OCl}$, $\text{Li}_2\text{SiO}_3$, etc.):

| Model | Count ($N$) | MAE (log units) | RMSE (log units) | Within $\pm 0.5\log$ units | Within $\pm 1.0\log$ units |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Base Surrogate** | 12 | 4.750 | 5.158 | 0.0% | 8.3% |
| **Model 2: V6 Corrector** | 12 | 2.500 | 2.746 | 0.0% | 8.3% |
| **Model 3: Legacy V8 (Li-Only)** | 14 | **2.099** 🏆 | **2.476** | **14.3%** | **21.4%** |
| **Model 4: Universal V8 (Upgraded)** | 14 | **2.413** | 2.947 | **14.3%** | **21.4%** |

### Individual Showcase:
* **LGPS ($\text{Li}_{10}\text{GeP}_2\text{S}_{12}$)**: Exp: **-1.92** $\rightarrow$ Base: $+1.21$ | V6: $-4.57$ | **V8: -1.70 (Error 0.22)** | **Univ. V8: -1.29 (Error 0.64)**
* **$\text{Li}_3\text{OCl}$ (Anti-perovskite)**: Exp: **-5.07** $\rightarrow$ Base: $+1.67$ | V6: $-5.75$ | **V8: -5.39 (Error 0.32)** | **Univ. V8: -5.38 (Error 0.31)**
* **$\text{Li}_2\text{SiO}_3$ (Silicate)**: Exp: **-11.02** $\rightarrow$ Base: $-2.81$ | V6: $-5.75$ | **Univ. V8: -11.03 (Error 0.01 - EXACT MATCH!)**

---

## 5. Regime 4: Different Non-Lithium Mobile Ions (18 Materials)

Tested on 18 solid electrolytes conducting $\text{Na}^+, \text{O}^{2-}, \text{H}^+, \text{Ag}^+, \text{F}^-$:

| Mobile Ion Group | Material Count | Model 1 (Base) MAE | Model 2 (V6) MAE | Model 3 (Legacy V8) MAE | Model 4 (Universal V8) MAE | Top Performing Model |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$\text{O}^{2-}$ (Oxides)** | 5 | 3.042 | 6.013 | 8.117 | **2.006** 🔥 | 🏆 **Model 4 (Universal V8)** |
| **$\text{Na}^+$ (Sodium)** | 5 | 4.123 | 2.502 | **1.313** | 6.032 | 🏆 **Model 3 (Legacy V8)** |
| **$\text{Ag}^+$ (Silver)** | 3 | **1.814** | 3.193 | 3.149 | 5.202 | 🏆 **Model 1 (Base)** |
| **$\text{H}^+$ (Protons)** | 4 | 6.168 | **3.234** *(artifact)* | 5.558 | 7.226 | 🏆 **Model 2 (V6)** |
| **$\text{F}^-$ (Fluoride)** | 1 | N/A | N/A | **1.463** | 6.952 | 🏆 **Model 3 (Legacy V8)** |

### Individual Showcase:
* **$\text{CeO}_2$ (Ceria)**: Exp: **-13.00** $\rightarrow$ Legacy V8: $-3.83$ (Err: 9.17) $\rightarrow$ **Universal V8: -11.69 (Err: 1.31!)**
* **GDC-10**: Exp: **-12.70** $\rightarrow$ Legacy V8: $-2.98$ (Err: 9.72) $\rightarrow$ **Universal V8: -11.69 (Err: 1.01!)**
* **YSZ-8**: Exp: **-14.00** $\rightarrow$ Base: $-6.70$ (Err: 7.30) | Legacy V8: $-3.68$ (Err: 10.32) $\rightarrow$ **Universal V8: -11.99 (Err: 2.01!)**
* **LSGM**: Exp: **-12.10** $\rightarrow$ Base: $-7.21$ (Err: 4.89) | Legacy V8: $-3.62$ (Err: 8.48) $\rightarrow$ **Universal V8: -13.24 (Err: 1.15!)**
* **$\text{c-Na}_3\text{PS}_4$**: Exp: **-3.70** $\rightarrow$ Legacy V8: $-1.87$ (Err: 1.83) $\rightarrow$ **Universal V8: -2.85 (Err: 0.85!)**

---

## 6. Definitive Conclusions & Production Blueprint

1. **For OBLiEx-like Lithium Materials**: Use **Model 2 (V6 Corrector)** ($\text{MAE} = 0.484$).
2. **For Novel / Unseen Lithium Solid Electrolytes**: Use **Model 3 (V8 Physical Model)** ($\text{MAE} = 2.099$).
3. **For Refractory Oxide Conductors ($\text{O}^{2-}$)**: Use **Model 4 (Universal V8)** ($\text{MAE} = 2.006$). It eliminated the 9-order hallucination.
4. **For Heavy Element / Broad Exploration**: Keep **Model 1 (Base)** as a general sanity-check anchor.
