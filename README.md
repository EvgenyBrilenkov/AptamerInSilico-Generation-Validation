# 🧬 End-to-End AI-Driven Aptamer Discovery Pipeline

## Overview

This repository implements a complete computational pipeline for the **generation** and **in silico validation** of high-affinity aptamers. The project combines deep learning (WGAN-GP) for sequence generation with structural bioinformatics (folding, docking, molecular dynamics) for validation.

**Goal:** Replace costly, time-consuming experimental screening (SELEX) with an AI-driven workflow that generates novel aptamer candidates and rigorously validates their binding potential.

## 🏗️ Pipeline Architecture

The pipeline consists of two major components:

### 1. 🧪 Generation (WGAN-GP)
Generates novel DNA/RNA aptamer sequences using a modified Wasserstein GAN with Gradient Penalty.

**Key Features:**
- Gumbel-Softmax for discrete sequence sampling
- K-mer matching loss for biological motif preservation
- Entropy regularization to ensure diversity
- Upsample + Conv1d architecture to avoid artifacts

**Output:** A library of 1000+ chemically valid, diverse aptamer sequences.

📂 **Repository:** [aptamer-generation](./Aptamer-Generation/)

---

### 2. 🔬 Validation (In Silico Pipeline)
A 6-block automated workflow to assess the binding affinity and stability of generated aptamers.

**Blocks:**
1. **ML Screening & Consensus:** Predict binding probability using Apipred, AptaTrans, AptaNet.
2. **Protein Folding:** Obtain 3D structures via ESMFold or AlphaFold DB.
3. **Secondary Structure Prediction:** Predict aptamer 2D structure (dot-bracket) using RNAfold.
4. **3D Aptamer Modeling:** Generate tertiary structures using NSP assembly + refinement.
5. **Molecular Docking:** Predict protein-aptamer complexes with HDOCK.
6. **Coarse-Grained MD:** Validate complex stability using Martini 3 force field in GROMACS.

**Output:** Ranked list of aptamer candidates with docking scores and MD stability metrics.

📂 **Repository:** [aptamer-validation](./Aptamer-Validation/)

---

## 📂 Repository Structure

```
aptamer-discovery-pipeline/
├── aptamer-generation/          # Generative model (WGAN-GP)
│   ├── data/
│   ├── weights/
│   ├── training_results/
│   ├── dna_seq_gen.py
│   ├── rna_seq_gen.py
│   ├── metrics.py
│   └── README.md
│
├── aptamer-validation/          # In silico validation pipeline
│   ├── docking_candidates/
│   ├── docking_results/
│   ├── mdp/
│   ├── scripts/
│   ├── 2D_aptamer_prediction.py
│   ├── Snakefile
│   ├── apipred_benchmark.py
│   ├── aptanet_benchmark.py
│   ├── aptatrans_benchmark.py
│   ├── preprocess_and_split.py
│   ├── retract_and_fold.py
│   ├── run_benchmarks_and_consensus.py
│   └── README.md
│
└── README.md                    # This file
```

### Analyze Results
Top candidates (based on docking score and MD stability) will be saved to `results/`.

## 📊 Results Summary

### Generation Performance

Epoch 199, the run saved in `Aptamer-Generation/training_results` and `Aptamer-Generation/weights`.

| Metric | RNA (Real) | RNA (Generated) | DNA (Real) | DNA (Generated) |
|--------|------------|-----------------|------------|-----------------|
| **GC Content** | 0.534 | 0.527 | 0.525 | 0.540 |
| **MFE (kcal/mol)** | -10.54 | -8.27 | -12.13 | -8.43 |
| **Avg. Length** | 51.06 | 45.50 | 52.83 | 42.58 |
| **Levenshtein Dist.** | — | 21.24 | — | 20.02 |

**Interpretation:**
- **GC Content:** 0.540 DNA and 0.527 RNA, within 0.02 of the real sequences (0.525 and 0.534).
- **Length:** 42.58 bp DNA and 45.50 bp RNA, shorter than the training sequences at 52.83 and 51.06.
- **MFE:** -8.43 DNA and -8.27 RNA. Real sequences are -12.13 and -10.54, the length-matched random baseline is -11.27 and -10.17. Per nucleotide the gap remains: -0.198 vs -0.230 and -0.213 DNA, -0.182 vs -0.206 and -0.199 RNA.
- **Levenshtein Distance:** 20.02 DNA and 21.24 RNA to the nearest training sequence. The baseline distances are 24.59 and 23.70 at the real sequence length, so the raw numbers are reported side by side with the lengths.

## 🧠 Technical Highlights

### Generation
- **WGAN-GP:** Stable training with meaningful loss metrics.
- **Gumbel-Softmax:** Differentiable discrete sampling with annealed temperature (`τ: 1.0 → 0.6`).
- **K-mer Loss:** Enforces biological motif similarity (2-mer and 3-mer frequencies).
- **Entropy Regularization:** Prevents mode collapse.

### Validation
- **Consensus ML:** Combines 3 independent models (Apipred, AptaTrans, AptaNet) for robust screening.
- **ESMFold:** State-of-the-art protein structure prediction.
- **NSP Assembly:** Generates multiple 3D conformations per aptamer to account for flexibility.
- **HDOCK:** Fast, accurate protein-RNA docking.
- **Martini 3 MD:** Coarse-grained simulation for long-timescale stability assessment.

## 🔮 Future Work

1. **Reinforcement Learning Loop:**
   - Use MD stability metrics (RMSD, RMSF, binding energy) as rewards.
   - Fine-tune the generator to produce sequences with higher predicted affinity.

2. **All-Atom MD:**
   - Transition from coarse-grained (Martini 3) to all-atom (AMBER/CHARMM) for top candidates.
   - Capture specific hydrogen bonds and electrostatic interactions.

3. **Experimental Validation:**
   - Synthesize top 5 candidates.
   - Test binding affinity in vitro (EMSA, SPR).

4. **Conditional Generation:**
   - Condition the generator on a specific target protein.
   - Produce task-specific aptamers for therapeutic applications.

## 📧 Contact

For questions or collaboration: ebrilenkov@mail.ru
