# Automated Resume Screening & JD Matcher

> **Explainable, Transformer-Based Candidate Screening with Granular Per-Requirement Alignment**

An end-to-end modular Python system that matches candidate resumes against job descriptions using dense sentence embeddings (`sentence-transformers`), section segmentation, structured entity extraction, hard-constraint filtering, and composite explainable scoring.

---

## 🎯 Architecture & Pipeline Stages

```
                        +--------------------------------+
                        |  Raw Resume (PDF / DOCX / TXT) |
                        +--------------------------------+
                                        |
                            [Stage 1: Parsing]
                                        v
                    +----------------------------------------+
                    |  Resume Section Segmentation & Chunks  |
                    +----------------------------------------+
                           /                          \
             [Stage 2: Entity Extraction]   [Stage 3: Dense Embeddings]
                         /                              \
                        v                                v
       +-------------------------------+   +-------------------------------+
       | Structured Candidate Profile  |   |  Resume Chunk Dense Vectors   |
       | (Skills, Years Exp, Degree)   |   |   (all-MiniLM-L6-v2, etc.)    |
       +-------------------------------+   +-------------------------------+
                        \                                /
                         \                              /
                          v                            v
               +--------------------------------------------------+
               |  [Stage 4: Matching & Explainable Scoring]       |
               |  - Chunk-to-Requirement Cosine Similarity Matrix |
               |  - Row-wise Max-Pooling (Best Evidence Alignment)|
               |  - Hard-Constraint Filtering (Pass / Fail)       |
               |  - Composite Weighted Scoring Breakdown          |
               +--------------------------------------------------+
                                        |
                                        v
               +--------------------------------------------------+
               | [Stage 6 & 7: FastAPI Endpoint & Modern Web UI]  |
               | Ranked Candidates + Explainable Sub-Score Cards  |
               +--------------------------------------------------+
```

---

## ⚖️ Bias Mitigation & Fairness Guidelines

To ensure non-discriminatory, merit-based screening, the following demographic and proxy attributes are **deliberately excluded** from the matching and scoring algorithms:

| Field / Attribute | Exclusion Rationale | Mitigation Strategy |
| :--- | :--- | :--- |
| **Candidate Name** | Prevents ethnic, racial, and gender bias in initial ranking. | Stripped during parsing; candidate is referenced solely via anonymized UUID / ID. |
| **Graduation Years** | Acts as an explicit proxy for candidate age (ageism). | Education extractor identifies **degree attainment level** (B.S., M.S., Ph.D.) without recording graduation dates. |
| **Physical Address / Zip Code** | Acts as a proxy for socioeconomic background and neighborhood demographics. | Omitted from candidate profile extraction. |
| **Gender / Pronouns / Photos** | Direct vectors for demographic discrimination. | Excluded from text chunks; profile pictures are not parsed. |
| **University Prestige / School Names** | Introduces socioeconomic and institutional bias. | Scoring evaluates verified skills and field of study rather than university name prestige. |

---

## 📁 Repository Structure

```
├── configs/
│   └── default_config.yaml         # Configurable model names, weights, chunking & thresholds
├── config/
│   ├── __init__.py
│   └── config_loader.py            # Strongly-typed Pydantic settings loader
├── data/
│   ├── skills_taxonomy.json        # Curated technical & soft skills taxonomy
│   ├── sample_jd.txt               # Sample Job Description for quick testing
│   └── .embedding_cache/           # Precomputed vector disk cache
├── parsing/                        # Stage 1: Document Ingestion & Chunking
│   ├── __init__.py
│   ├── pdf_parser.py               # PyMuPDF & pdfplumber text extraction stubs
│   ├── docx_parser.py              # python-docx parser stubs
│   ├── jd_parser.py                # JD parsing & Required vs Preferred splitting
│   ├── segmentation.py             # Section segmentation (Experience, Skills, Education)
│   └── chunker.py                  # Sentence/window-based chunking
├── extraction/                     # Stage 2: Structured Entity Extraction
│   ├── __init__.py
│   ├── models.py                   # Candidate profile dataclasses
│   ├── skills_extractor.py         # Taxonomy dictionary & fuzzy matching stubs
│   ├── experience_extractor.py     # Date range parsing & cumulative experience stubs
│   ├── education_extractor.py      # Degree hierarchy & field of study stubs
│   └── job_title_extractor.py      # Title extraction & seniority inference
├── embeddings/                     # Stage 3: Vector Embeddings & Caching
│   ├── __init__.py
│   ├── embedder.py                 # SentenceTransformer bi-encoder wrapper
│   ├── cross_encoder.py            # Optional cross-encoder joint scoring re-ranker
│   └── cache.py                    # SHA-256 hash-based embedding caching layer
├── matching/                       # Stage 4: Matching, Pooling & Explainable Scorer
│   ├── __init__.py
│   ├── models.py                   # Requirement match results & sub-score breakdowns
│   ├── similarity.py               # Pairwise cosine similarity matrix computation
│   ├── pooling.py                  # Max-pooling per JD requirement
│   ├── hard_constraints.py         # Pass/Fail qualification filter
│   ├── scorer.py                   # Composite weighted score aggregator
│   └── matcher_pipeline.py         # End-to-end pipeline orchestrator
├── eval/                           # Stage 5: Evaluation & Ablation Harness
│   ├── __init__.py
│   ├── metrics.py                  # Precision@K, Recall@K, NDCG@K, MRR implementations
│   ├── eval_runner.py              # Labeled dataset evaluation runner
│   ├── ablation.py                 # Ablation study comparisons
│   └── sample_eval_dataset.csv     # Sample ground-truth benchmark CSV
├── api/                            # Stage 6: FastAPI Application
│   ├── __init__.py
│   ├── main.py                     # /match, /health, /api/config routes
│   ├── schemas.py                  # Pydantic request / response models
│   └── dependencies.py             # Singleton pipeline & config injection
├── frontend/                       # Stage 7: Web Application UI
│   ├── index.html                  # Responsive UI layout
│   ├── styles.css                  # Modern dark-mode glassmorphic styling
│   └── app.js                      # Dynamic file upload & accordion renderer
├── pyproject.toml                  # Python package configuration
├── requirements.txt                # Project dependencies
└── README.md                       # Documentation & benchmarks
```

---

## 🚀 Quickstart & Setup

### 1. Environment Setup

```bash
# Create and activate virtual environment
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Run the Development Server & Web UI

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Once running:
- Open your browser at **`http://localhost:8000`** to access the interactive web screening interface.
- Open **`http://localhost:8000/docs`** for the interactive Swagger API documentation.

### 3. Run Benchmark Evaluation

```bash
python -m eval.eval_runner --dataset ./eval/sample_eval_dataset.csv
```

### 4. Run Ablation Experiments

```bash
python -m eval.ablation
```

---

## 📊 Evaluation & Ablation Results Template

Use this template to record performance metrics as you implement and iterate on your NLP components:

### Ranking Quality (Ground Truth Benchmark)

| Model Configuration | Precision@1 | Precision@3 | Precision@5 | NDCG@3 | NDCG@5 | MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Baseline (Full-Text Cosine Similarity)* | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| *Chunk-Level Semantic Only* | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| *Chunk-Level + Skills Taxonomy* | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Proposed Composite Pipeline (Full)** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |

### Ablation Study Summary

| Pipeline Variation | NDCG@5 | Precision@3 | MRR | Δ NDCG@5 |
| :--- | :---: | :---: | :---: | :---: |
| **Full Proposed Pipeline** | **—** | **—** | **—** | **Ref** |
| w/o Chunk-Level Matching (Document-level) | — | — | — | — |
| w/o Hard-Constraint Filtering | — | — | — | — |
| w/o Structured Skills Taxonomy | — | — | — | — |
| w/o Cross-Encoder Re-Ranking | — | — | — | — |

---

## 🔧 Configuration Reference (`configs/default_config.yaml`)

Every stage of the pipeline is completely configurable:

```yaml
embeddings:
  bi_encoder_model: "sentence-transformers/all-MiniLM-L6-v2"
  cross_encoder_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  use_cross_encoder_rerank: false
  device: "cpu"
  cache_embeddings: true

chunking:
  strategy: "section_sentence" # "section_sentence" | "sliding_window" | "paragraph"
  chunk_size_tokens: 128
  chunk_overlap_tokens: 32

scoring:
  weights:
    semantic_similarity: 0.50
    skills_match: 0.25
    experience_match: 0.15
    education_match: 0.10
  hard_constraints:
    enforce_min_experience: true
    enforce_min_education: false
    enforce_must_have_skills: false
```

---

## 💡 Implementation Stubs (Where to build your algorithms)

Each module contains explicit `# TODO [Stage X]:` blocks with complete function contracts and docstrings:

- **`parsing/pdf_parser.py`** & **`docx_parser.py`**: Document parsing and text cleanup
- **`parsing/segmentation.py`**: Boundary detection for Experience, Education, Skills sections
- **`parsing/jd_parser.py`**: Extraction of required vs preferred qualifications
- **`parsing/chunker.py`**: Granular sentence & token window chunking
- **`extraction/skills_extractor.py`**: Taxonomy lookup, n-gram extraction & fuzzy matching
- **`extraction/experience_extractor.py`**: Regex date interval extraction & total experience aggregation
- **`extraction/education_extractor.py`**: Degree classification and hierarchy ranking
- **`embeddings/embedder.py`**: SentenceTransformers batch encoding
- **`matching/similarity.py`**: Pairwise cosine similarity matrix computation
- **`matching/pooling.py`**: Row-wise max-pooling for requirement alignment
- **`matching/hard_constraints.py`**: Non-negotiable cutoff evaluations
- **`matching/scorer.py`**: Multi-dimensional composite score synthesis
- **`eval/metrics.py`**: Precision@K, Recall@K, NDCG@K, MRR computations
