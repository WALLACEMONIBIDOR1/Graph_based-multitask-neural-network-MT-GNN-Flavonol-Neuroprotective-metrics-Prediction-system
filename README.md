# Graph_based-multitask-neural-network-MT-GNN-Flavonol-Neuroprotective-metrics-Prediction-system
Myricetin-anchored Multitask Graph Neural Network (GAT + RDKit/Mordred) for predicting neuroprotective efficacy (pEC50), antioxidant potency (pIC50), and BBB permeability (logBB), paired with combinatorial enumeration and Pareto multi-parameter lead optimization.
# Myricetin-Anchored Multitask Graph Neural Network (MT-GNN)

**A Quantitative Neuroprotection & Virtual Lead Optimization Framework for CNS-Penetrant Flavonol Analogs**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyTorch_Geometric-MT--GNN-EE4C2C?logo=pytorch&logoColor=white)](https://pyg.org/)
[![RDKit](https://img.shields.io/badge/Cheminformatics-RDKit_%7C_Mordred-008080)](https://www.rdkit.org/)
[![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

**Myricetin** ($3,3',4',5,5',7$-hexahydroxyflavone) exhibits multimodal neuroprotective activity across oxidative stress, neuroinflammation, and protein aggregation models. However, its central nervous system (CNS) translation is limited by excessive topological polar surface area ($\text{TPSA} \approx 151\text{ \AA}^2$) and poor blood-brain barrier (BBB) permeability ($\log\text{BB} < -1$).

Rather than training on a sparse single-compound dataset, this framework anchors myricetin within the broader **2-phenylchromen-4-one** polyhydroxylated flavonol chemical space. Using inductive transfer learning across mechanistically coupled biological and pharmacokinetic endpoints, the pipeline predicts potency and CNS bioavailability simultaneously, validates zero-shot generalization on a quarantined myricetin cluster, and prioritizes semi-synthetic analogs via Pareto multi-parameter optimization (MPO).

---

## Target Endpoints

| Task Head | Endpoint Category | Metrics & Experimental Scope |
| :--- | :--- | :--- |
| **Head 1** | **Neuroprotective Efficacy** ($pEC_{50}$) | Cell rescue and viability in neurotoxin-challenged neuronal models (e.g., SH-SY5Y, PC12 exposed to $A\beta$, 6-OHDA, rotenone, or $H_2O_2$) |
| **Head 2** | **Antioxidant Scavenging** ($pIC_{50}$) | Radical scavenging and lipid peroxidation inhibition across DPPH, ABTS, and ORAC assays |
| **Head 3** | **CNS Pharmacokinetics** ($\log\text{BB}$ / $\log\text{PS}$) | Blood-brain barrier permeability and steady-state brain-to-blood partition coefficients |

---

## Methodology & Architecture

### 1. Automated Data Curation & Harmonization
* **Multi-Source Extraction:** Programmatic retrieval from **ChEMBL (v33)**, **PubChem BioAssay**, and **BindingDB** via REST APIs.
* **Substructure Filtering:** RDKit SMARTS filtering for the `2-phenylchromen-4-one` core (encompassing quercetin, kaempferol, fisetin, morin, galangin, and myricetin-related scaffolds) with a molecular weight cutoff of $\text{MW} \le 800\text{ Da}$.
* **Assay Standardization:** Conversion of $K_i$, $K_d$, $IC_{50}$, and $EC_{50}$ values to negative logarithmic molar units ($pXC_{50}$), metadata annotation (cell line, neurotoxin, incubation window), and intra-assay Z-score normalization.

### 2. Multi-Modal Hybrid MT-GNN
* **Molecular Representations:** Undirected molecular graphs in **PyTorch Geometric** (atom type, hybridization, formal charge, aromaticity, bond order) fused with **2048-bit $\text{ECFP}_4$** structural fingerprints and curated 2D/3D physicochemical descriptors (**RDKit** & **Mordred**).
* **Encoder & Loss:** A **Graph Attention Network (GAT)** resolves local pharmacophoric motifs—specifically the B-ring pyrogallol ($3',4',5'$-trihydroxy) and C-ring 3-hydroxyl groups—before global pooling, dense descriptor concatenation, and joint training across three continuous regression heads using **masked MSE loss** to handle sparse task labels.

### 3. Two-Tier Validation & Leakage Controls
Because flavonols share a conserved flavone scaffold, standard Bemis-Murcko splits leak close structural analogs across folds. Evaluation enforces two strict tiers with pre-split isolation of all scalers, imputers, and Z-score statistics:
1. **Internal Cross-Validation:** **Butina Tanimoto similarity clustering** (`0.6` cutoff) benchmarked against single-task **Random Forest**, **XGBoost**, and **SVR** baselines using RMSE, MAE, and Pearson's $R^2$.
2. **External Zero-Shot Benchmark:** Complete quarantine of **myricetin** and its direct derivatives (**myricitrin**, **laricitrin**, **syringetin**) from training to evaluate out-of-distribution generalization, paired with a pyrogallol fine-tuning ablation check.
3. **Applicability Domain (AD):** Nearest-neighbor Tanimoto similarity thresholds and latent-space PCA boundaries flag virtual analogs outside reliable chemical space coverage.

### 4. Interpretability & Combinatorial Pareto Screening
* **Mechanistic Attribution:** **SHAP** descriptor importance combined with **GAT atomic attention heatmaps** to verify B-ring pyrogallol and substituent contributions.
* **Virtual Lead Enumeration:** RDKit `rdChemReactions` systematically modifies myricetin's reactive hydroxyl positions ($\text{C3, C5, C7, C3', C4', C5'}$) via selective *O*-methylation, lipophilic ester/carbamate prodrug derivatization, and bioisosteric fluorine substitutions (~5,000–10,000 virtual candidates).
* **Pareto MPO Filtering:** Candidates are ranked along the Pareto front to maximize predicted $pEC_{50}$ and $\log\text{BB}$ ($> -0.5$) while enforcing synthetic feasibility ($\text{SA Score} < 4.5$).

---

## Repository Structure

```text
myricetin-mt-gnn/
├── app/                        # Interactive Streamlit app & Myricetin Analog Explorer
├── configs/                    # YAML/JSON configurations for splits, features & Optuna
├── data/
│   ├── raw/                    # Raw REST API dumps (git-ignored)
│   ├── interim/                # Harmonized pXC50 tables & quarantined Myricetin Cluster
│   └── processed/              # PyG graph datasets, ECFP4 fingerprints & Mordred matrices
├── docker/                     # Dockerfile and container runtime definitions
├── models/                     # Saved MT-GNN checkpoints, scalers & baseline artifacts
├── notebooks/                  # Exploratory SAR analysis and ablation checks
├── reports/                    # Validation metrics, SHAP plots, attention maps & Pareto leads
├── src/
│   ├── curation/               # ChEMBL, PubChem & BindingDB clients + SMARTS filtering
│   ├── features/               # PyG graph featurizer, ECFP4 & Mordred pipelines
│   ├── models/                 # Hybrid GAT MT-GNN, masked MSE loss & tabular baselines
│   ├── validation/             # Butina clustering, zero-shot evaluator & AD checks
│   └── screening/              # rdChemReactions enumerator & Pareto MPO ranker
├── tests/                      # Unit tests for leakage isolation, splits & featurization
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
