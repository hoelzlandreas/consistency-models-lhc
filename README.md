# Consistency Models for Rapid LHC Event Generation

Bachelor's thesis by **Andreas Hölzl** (Heidelberg University, Institute for Theoretical Physics, 2024).

This repository implements **Consistency Models (CM)** distilled from **Conditional Flow Matching (CFM)** teacher models with Transformer and MLP backbones to accelerate generative simulation of Large Hadron Collider (LHC) Drell-Yan events ($pp \to Z/\gamma^* + \{1, 2, 3\}\text{ jets}$).

> **Thesis PDF:** [Consistency_Models_for_Rapid_LHC_Event_Generation.pdf](thesis/Consistency_Models_for_Rapid_LHC_Event_Generation.pdf)

---

## Key Results

Consistency Models replace the iterative ODE integration required by Conditional Flow Matching (60–68 network evaluations) with **1 to 16 network evaluations**, achieving a **5×–60× sampling speedup** for generating 300,000 LHC events while preserving physical fidelity (measured via a trained neural classifier's ROC AUC, where `0.50` is indistinguishable from ground truth):

| Model | Network Evaluations | Z+1 Jet AUC | Z+1 Jet Time (s) | Z+2 Jets AUC | Z+2 Jets Time (s) | Z+3 Jets AUC | Z+3 Jets Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CFM (Teacher)** | 60–68 | 0.561 | 496.2 | 0.530 | 716.0 | 0.552 | 846.0 |
| **CM (1-step)** | 1 | 0.561 | 7.8 | 0.558 | 11.6 | 0.641 | 15.0 |
| **CM (2-step)** | 2 | 0.552 | 15.6 | 0.552 | 23.1 | 0.621 | 32.0 |
| **CM (3-step)** | 3 | 0.542 | 31.2 | 0.540 | 46.3 | 0.592 | 62.0 |
| **CM (8-step)** | 8 | 0.538 | 62.4 | 0.538 | 92.2 | 0.595 | 124.0 |
| **CM (16-step)** | 16 | — | — | 0.539 | 184.5 | 0.583 | 248.0 |

- On **Z+1 Jet** and **Z+2 Jets**, multistep Consistency Models (~6–8 steps) match or outperform the CFM teacher's classifier AUC at roughly **~10× faster** generation speed.
- On **Z+3 Jets**, Consistency Models still deliver a large speedup, with room for future improvements via alternative trajectories and higher-order ODE solvers during distillation.

---

## Repository Structure

```text
.
├── run_Zn.py                    # Main entrypoint for Z+{1,2,3} Jets experiments
├── run_toy.py                   # Entrypoint for toy distribution experiments
├── requirements.txt             # Python dependencies
├── Source/
│   ├── Experiments/             # Experiment runners (ExperimentBase, z1, z2, z3, toy)
│   ├── Models/                  # Generative models (ModelBase, cfm.py, cm.py)
│   ├── Networks/                # Neural architectures (transformer.py, mlp.py, vblinear.py)
│   └── Util/                    # Physics observables, preprocessing, classifier eval, plotting
├── configs/
│   ├── local_example.yaml       # Example local experiment configuration
│   └── gpu_example.yaml         # Example GPU cluster experiment configuration
├── runfiles/                    # Example PBS cluster submission scripts
├── notebooks/
│   ├── 01_half_moons_prototype.ipynb   # Early CM/CFM prototype on Half-Moons
│   ├── 02_z_jets_prototype.ipynb       # Early CM/CFM prototype on Z+Jets
│   ├── 03_evaluation_plots.ipynb       # Metric & ROC/AUC evaluation plots
│   └── 04_thesis_figures.ipynb         # Figures generated for the thesis
├── scipostphys-matplotlib/      # Publication-quality matplotlib font/style assets
└── thesis/
    ├── Consistency_Models_for_Rapid_LHC_Event_Generation.pdf
    ├── main.tex                 # LaTeX thesis source & chapters
    ├── ref.bib                  # Bibliography
    └── figures/                 # Thesis figures
```

---

## Getting Started

### 1. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Data

The raw LHC Drell-Yan event datasets (`z_1jet.npy`, `z_2jet.npy`, `z_3jet.npy`, ~287 MB total) are not tracked in this repository. Place your `.npy` dataset files under `./data/` and update `data_path` in your YAML config (see [configs/local_example.yaml](configs/local_example.yaml)).

### 3. Running Experiments

**Train or evaluate from a YAML config:**
```bash
python run_Zn.py configs/local_example.yaml
```

**Resume or sample from an existing run directory:**
```bash
python run_Zn.py --warm_start_path="./runs/example_run" --train=False --sample=True --plot=True
```

**Run toy experiments:**
```bash
python run_toy.py configs/local_example.yaml
```

---

## Acknowledgements

- The core experiment framework (`Source/Experiments`, `Source/Models/ModelBase.py`, `Source/Networks`, `Source/Util`) is built upon [NathanHuetsch/GenerativeJetting](https://github.com/NathanHuetsch/GenerativeJetting) from the ITP Heidelberg group, extended in this thesis with Consistency Model distillation (`Source/Models/cm.py`), multistep sampling, and classifier-based evaluation.
- Plotting typography uses `scipostphys-matplotlib` (Bitstream Charter).
