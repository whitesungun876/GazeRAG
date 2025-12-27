# GazeRAG: Anatomical Priors from Radiologists' Gaze for Retrieval-Augmented Generation

**GazeRAG** is a lightweight research framework that incorporates **radiologists' eye-gaze signals** as **interpretable anatomical priors** to guide document retrieval in retrieval-augmented generation (RAG) systems.  
Rather than retraining retrievers or building complex multimodal models, GazeRAG injects gaze information as a **soft bias** into standard sparse–dense hybrid retrieval pipelines.

This project was developed as part of the course **Computational Cognitive Science 3** at the **University of Copenhagen**.

***

## 🧠 Motivation

Most RAG systems rely purely on textual similarity, even in domains like radiology where expert reasoning is fundamentally visual.  
Eye-tracking studies show that radiologists' fixations align closely with diagnostically relevant anatomical regions (e.g., **lungs**, **mediastinum**, **pleura**).

**Key question:**  
> Can radiologists' gaze be transformed into interpretable anatomical priors that improve retrieval alignment — *without retraining retrievers or modifying generators*?

GazeRAG answers this by isolating and studying the **retrieval component** of RAG under gaze-guided biases.

***

## 🧩 Overview

**Core idea:**  
Radiologists' gaze → anatomical regions → weighted anatomical priors → retrieval bias

GazeRAG integrates gaze in two complementary ways:

1. **Gaze-guided query expansion**  
   Injects anatomy tokens (e.g., `left_lung`, `mediastinum`) into the query, weighted by gaze duration.  
2. **Gaze-aware re-ranking**  
   Re-orders retrieved documents based on alignment between gaze-derived anatomy and document anatomy tags.

Both methods operate on top of a **hybrid sparse–dense retriever (BM25 + dense embeddings)**.

***

## 📁 Repository Structure

```
GazeRAG/
├── scripts/                  # Core pipeline scripts
│   ├── build_bm25_index.py
│   ├── doc_anatomy_tagger.py
│   ├── align_and_filter_gaze.py
│   ├── extract_gaze_concepts.py
│   ├── run_gazerag_full.py
│   └── sensitivity_sweep.py
├── configs/                  # Experiment and model configs
├── data/
│   ├── external/             # (Not included) Raw datasets (e.g., EGD-CXR)
│   └── processed/            # Processed gaze tokens and anatomy priors
├── experiments/
│   ├── runs/                 # Retrieval outputs and metrics
│   └── analysis/             # Query-group and bootstrap analyses
├── README.md
├── pyproject.toml / requirements.txt
└── main.tex                  # Course paper (LaTeX)
```

> **Note:** Raw datasets and large indexes are intentionally excluded.  
> See *Data Setup* below for instructions.

***

## 📊 Dataset

GazeRAG is evaluated on **EGD-CXR**, an eye-gaze dataset for chest X-ray interpretation:

- 1,142 chest X-ray studies  
- Expert radiologists' fixation coordinates and durations  
- Corresponding radiology reports  
- 200 report-derived retrieval queries  

**Dataset source:**  
EGD-CXR (PhysioNet / *Scientific Data*)  
➡️ Please follow the original dataset license and access instructions.

***

## ⚙️ Installation

Create a clean Python environment (recommended):

```bash
conda create -n gazerag python=3.11
conda activate gazerag
pip install -r requirements.txt
```

Alternatively, using `pyproject.toml`:

```bash
pip install -e .
```

***

## Quick Start

```bash
pip install -r requirements.txt
python scripts/build_bm25_index.py
python scripts/run_gazerag_full.py --mode hybrid_expansion
```

***

## 🚀 Reproducing the Core Pipeline

Minimal reproduction path used in the paper:

1. **Build retrieval corpus and BM25 index**
   ```bash
   python scripts/build_corpus.py
   python scripts/build_bm25_index.py
   ```
2. **Tag documents with anatomical labels**
   ```bash
   python scripts/doc_anatomy_tagger.py \
     --corpus data/processed/corpus_chunks.jsonl \
     --out data/processed/corpus_chunks_tagged.jsonl
   ```
3. **Process and align gaze data**
   ```bash
   python scripts/align_and_filter_gaze.py \
     --gaze data/external/EGD-CXR/eye_gaze.csv
   ```
4. **Extract gaze-to-anatomy priors**
   ```bash
   python scripts/extract_gaze_concepts.py
   ```
5. **Run retrieval experiments**
   ```bash
   python scripts/run_gazerag_full.py \
     --mode hybrid_expansion
   ```

**Supported modes:**
- `dense`  
- `hybrid`  
- `hybrid_expansion`  
- `hybrid_rerank`  
- `hybrid_combined`

## Expected Outputs

- Retrieval runs: `experiments/runs/*.jsonl`
- Metrics: `experiments/runs/*.metrics.json`
- Analysis: `experiments/analysis/*.csv`

***

## 📈 Evaluation

**Metrics:**
- MRR@10  
- nDCG@10  
- Recall@5 / Recall@10  

**Additional analyses:**
- Query-type grouping (anatomy-explicit vs. implicit)  
- Sensitivity sweeps over gaze thresholds  
- Bootstrap confidence intervals for ranking metrics  

***

## 🔍 Key Findings

- Hybrid retrieval substantially outperforms dense-only baselines.  
- Gaze integration yields small but stable improvements in ranking quality.  
- Gaze primarily refines document order rather than retrieving entirely new documents.  
- Effects are consistent across normalization and fusion strategies, supporting a **conservative soft-prior design**.

***

## ⚖️ Ethical Considerations

- Eye-tracking data may be personally identifiable and reflect reading habits rather than diagnostic intent.  
- GazeRAG is intended as a *human-in-the-loop retrieval aid*, **not a replacement for expert judgment**.

***

## 👩‍💻 Course & Authorship

**Author:** Jieyu Lian  
**Course:** Computational Cognitive Science 3  
**Institution:** University of Copenhagen  

---

## 📚 Citation

If you use or build upon this work, please cite the accompanying course paper:

```bibtex
@article{gazerag2024,
  title={GazeRAG: Anatomical Priors from Radiologists' Gaze for Retrieval-Augmented Generation},
  author={Lian, Jieyu},
  year={2024}
}
```

***

## 📜 License

This repository is released for **academic and educational use only**.  
Please respect the licenses of all external datasets and models.





