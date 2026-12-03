# Consistency Models for Rapid LHC Event Generation

Bachelor's Thesis — Institute for Theoretical Physics (ITP), Heidelberg University (August 2024)  
**Author:** Andreas Hölzl

This repository contains the code, notebooks, and thesis document for my Bachelor's thesis investigating **Consistency Models (CM)** distilled from **Conditional Flow Matching (CFM)** teacher models to accelerate generative simulation of Large Hadron Collider (LHC) Drell-Yan ($Z + n\text{ jets}$) events.

> **Attribution:** The experiment framework (`Source/`, `run_Zn.py`, `run_toy.py`, and plotting utilities) is built on top of [NathanHuetsch/GenerativeJetting](https://github.com/NathanHuetsch/GenerativeJetting), extended with Consistency Model distillation (`Source/Models/cm.py`), multistep sampling, and classifier-based evaluation.

---

## Overview

Modern score-based diffusion and Conditional Flow Matching models produce high-fidelity LHC phase-space samples, but require dozens of sequential ODE solver evaluations per batch. **Consistency Models** map noisy states along the probability-flow ODE trajectory directly back to the data distribution in a single step—or in a small number of refinement steps—trading a small amount of flexibility for a **5×–60× sampling speedup**.

Key contributions in this thesis:
- Implemented **Consistency Distillation** (`Source/Models/cm.py`) on top of Transformer-based **Conditional Flow Matching** teachers (`Source/Models/cfm.py`).
- Implemented **multistep consistency sampling** to study the quality-vs.-speed Pareto frontier.
- Evaluated generated $Z + 1\text{ jet}$, $Z + 2\text{ jets}$, and $Z + 3\text{ jets}$ kinematic distributions using 1D Wasserstein & Energy distances, invariant mass ($M_{\ell\ell}$) and angular ($\Delta R$) observables, and a **neural classifier metric (ROC AUC & likelihood-ratio reweighting)**.

---

## Key Results

Classifier ROC AUC (closer to `0.50` = indistinguishable from ground-truth simulation) and generation time (in seconds for 300,000 events) across jet multiplicities:

| Model | Network Evaluations (NFE) | Z + 1 Jet AUC | Z + 1 Jet Time (s) | Z + 2 Jets AUC | Z + 2 Jets Time (s) | Z + 3 Jets AUC | Z + 3 Jets Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CFM (Teacher)** | 68 / 62 / 60 | 0.561 | 496.2 | 0.530 | 716.0 | 0.552 | 846.0 |
| **CM (1-step)** | 1 | 0.561 | 7.8 | 0.558 | 11.6 | 0.641 | 15.0 |
| **CM (2-step)** | 2 | 0.552 | 15.6 | 0.552 | 23.1 | 0.621 | 32.0 |
| **CM (3-step)** | 3 | 0.542 | 31.2 | 0.540 | 46.3 | 0.592 | 62.0 |
| **CM (8-step)** | 8 | 0.538 | 62.4 | 0.538 | 92.2 | 0.595 | 124.0 |
| **CM (16-step)** | 16 | — | — | 0.539 | 184.5 | 0.583 | 248.0 |

On $Z + 1\text{ jet}$ and $Z + 2\text{ jets}$, Consistency Models match or closely approach the CFM teacher's sample quality with **~6–8 steps**, achieving an **~10× speedup** in event generation.

---

## Repository Structure

```text
.
├── run_Zn.py                  # Main entrypoint for Z + 1/2/3 jets experiments
├── run_toy.py                 # Entrypoint for toy distribution experiments
├── requirements.txt           # Python dependencies
├── Source/
│   ├── Experiments/           # ExperimentBase, z1, z2, z3, and toy experiment pipelines
│   ├── Models/                # ModelBase, Conditional Flow Matching (cfm.py), Consistency Model (cm.py)
│   ├── Networks/              # Transformer, MLP, and variational Bayesian linear layers
│   └── Util/                  # Preprocessing, physics observables, classifier metric, plotting
├── configs/
│   ├── local_example.yaml     # Example configuration for local testing
│   └── gpu_example.yaml       # Example configuration for GPU training/distillation
├── runfiles/                  # Example PBS cluster job scripts
├── notebooks/
│   ├── 01_half_moons_prototype.ipynb   # 2D Half-Moons CFM & CM prototype
│   ├── 02_z_jets_prototype.ipynb       # Early Z+Jets CM prototyping notebook
│   └── 03_evaluation_plots.ipynb       # Metric & classifier comparison plotting notebook
├── scipostphys-matplotlib/    # Matplotlib typography style used for physics plots
└── thesis/
    ├── Consistency_Models_for_Rapid_LHC_Event_Generation.pdf
    ├── main.tex               # LaTeX thesis source & chapters
    └── figures/               # Figures included in the thesis
```

---

## Getting Started

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare data

The raw LHC Drell-Yan event arrays (`z_1jet.npy`, `z_2jet.npy`, `z_3jet.npy`) are not tracked in git due to file size. Place them under `./data/` and update `data_path` in your YAML config (see `configs/local_example.yaml` or `configs/gpu_example.yaml`).

### 3. Run an experiment

```bash
# Train or distill from a YAML configuration
python run_Zn.py configs/local_example.yaml

# Resume / sample / plot from an existing run directory
python run_Zn.py --warm_start_path="./runs/example_run" --train=False --sample=True --plot=True
```

---

## Thesis Document

The full compiled Bachelor's thesis is available at [`thesis/Consistency_Models_for_Rapid_LHC_Event_Generation.pdf`](thesis/Consistency_Models_for_Rapid_LHC_Event_Generation.pdf), along with the cleaned LaTeX source in [`thesis/`](thesis/).
