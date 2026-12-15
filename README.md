# 🧬 End-to-End AI-Driven Aptamer Discovery Pipeline

## Overview

This repository contains a WGAN-GP generator of DNA and RNA aptamer sequences and the scripts of an in silico validation cascade. The online part of this submission is generation.

**Goal:** Propose chemically plausible aptamer sequences before a wet-lab screen. The runnable service returns those sequences. A local affinity call exists only so the endpoint can be shown; it is not a reliable binding measurement.

## 🏗️ Pipeline Architecture

The pipeline consists of two major components:

### 1. 🧪 Generation (WGAN-GP)
Generates novel DNA/RNA aptamer sequences using a modified Wasserstein GAN with Gradient Penalty.

**Key Features:**
- Gumbel-Softmax for discrete sequence sampling
- K-mer matching loss for biological motif preservation
- Entropy regularization to ensure diversity
- Upsample + Conv1d architecture to avoid artifacts

**Output:** Sequences from the saved generator, epoch 199. The service returns 1 to 64 sequences per call.

📂 **Repository:** [aptamer-generation](./Aptamer-Generation/)

---

### 2. 🔬 Validation (In Silico Pipeline)
A 6-block workflow for binding and stability. It is not deployed in this submission. The team asked not to publish the external model weights and data, and folding, docking, and MD need a cluster. Checked-in files from an earlier batch run on known pairs: `Aptamer-Validation/docking_candidates/candidates_for_docking.csv` and `Aptamer-Validation/docking_results/final_ranked_candidates_hdock.csv`.

**Blocks:**
1. **ML Screening & Consensus:** Predict binding probability using Apipred, AptaTrans, AptaNet.
2. **Protein Folding:** Obtain 3D structures via ESMFold or AlphaFold DB.
3. **Secondary Structure Prediction:** Predict aptamer 2D structure (dot-bracket) using RNAfold.
4. **3D Aptamer Modeling:** Generate tertiary structures using NSP assembly + refinement.
5. **Molecular Docking:** Predict protein-aptamer complexes with HDOCK.
6. **Coarse-Grained MD:** Validate complex stability using Martini 3 force field in GROMACS.

**Checked-in output:** the consensus shortlist and the HDOCK score table from that earlier run. MD trajectories are not part of this submission.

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
├── inference/                   # local generation service
│   ├── server.py
│   ├── model.py
│   ├── page.html
│   └── weights/
│
├── docs/ml_system_design_doc.md
│
└── README.md                    # This file
```

## Online service

From the repository root:

```bash
python inference/server.py
```

Open `http://127.0.0.1:8765/`. Choose DNA or RNA and a count from 1 to 64, then generate. The affinity button calls a local model so the endpoint exists. That score is not a reliable affinity: the validation cascade is not deployed here.

### Analyze Results
The synthesis shortlist from the earlier batch run is the HDOCK table `Aptamer-Validation/docking_results/final_ranked_candidates_hdock.csv`.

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
These blocks describe the cascade. The online service does not run them.

- **Consensus ML:** Three models (Apipred, AptaTrans, AptaNet) on known pairs in the earlier batch run.
- **ESMFold:** Protein structure prediction, with AlphaFold DB when a long chain does not fold.
- **NSP Assembly:** Generates multiple 3D conformations per aptamer to account for flexibility.
- **HDOCK:** Protein-aptamer docking. The checked-in table is `final_ranked_candidates_hdock.csv`.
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
