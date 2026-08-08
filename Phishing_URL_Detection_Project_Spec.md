# Intelligent Phishing URL Detection Using Transformer-Based Deep Learning and Anomaly Detection

**B.Tech CE/IT — Semester 7 — Engineering Project-II (2ET1000701P)**

---

## 1. Project Overview

**Title:** Intelligent Phishing URL Detection Using Transformer-Based Deep Learning and Anomaly Detection

**Type:** AI/ML/Data Science

**Domain:** Cybersecurity / Infrastructure and GEOAI

**Objective:**
Develop an AI-driven system that detects phishing URLs by combining a BERT-based NLP transformer model with LSTM sequence modeling and anomaly detection techniques (Isolation Forest, One-Class SVM, Autoencoder), enabling detection of both known and previously unseen (zero-day) phishing attacks — without relying purely on handcrafted features or blacklists.

---

## 2. Problem Statement

Traditional phishing detection methods have significant limitations:

- **Blacklist-based systems** cannot detect newly created phishing websites (short-lived, often live for hours).
- **Machine learning models** (Logistic Regression, TF-IDF) rely heavily on handcrafted, manually engineered features and frequently misclassify benign URLs as threats.
- **Zero-day phishing attacks** — novel patterns not seen during training — remain very hard to detect.
- **Attackers continuously evolve** URL patterns (domain-squatting, typo-squatting, homoglyphs, compound-word splits) to evade static defenses.

This project aims to build a more adaptive, feature-learning-based detection system that combines deep contextual language understanding with statistical anomaly detection to catch both obvious and subtle phishing attempts.

---

## 3. Proposed Approach / Architecture

```
                     Raw URL
                        │
               Data Cleaning & Preprocessing
                        │
               Character/Subword Tokenizer
                        │
                  BERT (fine-tuned)
                        │
                URL Embedding Vector
                        │
                      LSTM Layer
                        │
         ┌──────────────┴───────────────┐
         │                              │
   Lexical/URL Features           Anomaly Detection Layer
   (length, digits, symbols,      (Isolation Forest,
   IP presence, hyphens, etc.)     One-Class SVM, Autoencoder)
         │                              │
         └──────────────┬───────────────┘
                        │
               Feature Fusion Layer
                        │
                Dense Classifier (Sigmoid)
                        │
              Output: Legitimate (0) / Phishing (1)
```

### Core Components

| Component | Technique | Purpose |
|---|---|---|
| NLP Encoder | BERT (fine-tuned, bert-base) | Learn contextual/semantic patterns directly from raw URL text |
| Sequence Model | LSTM | Capture sequential/character-order dependencies in URLs |
| Anomaly Detection #1 | Isolation Forest | Flag structurally unusual URLs via random partitioning |
| Anomaly Detection #2 | One-Class SVM | Boundary-based detection of outlier URLs |
| Anomaly Detection #3 | Autoencoder | Reconstruction-error based anomaly scoring |
| Classifier | Dense layer + Sigmoid | Final binary classification (phishing/legitimate) |

---

## 4. Dataset

### 4.1 Chosen Sources (Final Decision)

| Source | Type | Notes |
|---|---|---|
| **Tranco Top 1M** (https://tranco-list.eu/) | Legitimate domains | Curated, ranked, trustworthy — need to prefix `https://` to form full URLs |
| **PhishTank** (https://phishtank.org/developer_info.php) | Phishing URLs | Community-verified phishing clearing house |
| **URLhaus** (https://urlhaus.abuse.ch/) | Phishing/malware URLs | Abuse.ch — real-time updated malicious URL feed |

**OpenPhish excluded** — free tier feed is limited (~500 active URLs at a time), negligible volume compared to PhishTank + URLhaus; decision documented for the abstract/guide.

### 4.2 Dataset Format

Raw URLs required (NOT pre-extracted feature CSVs) since BERT tokenization needs raw text input.

```csv
url,label
https://google.com,0
https://github.com,0
http://paypal-login-secure.xyz,1
http://bank-secure-update.ru,1
```

- `url` — raw web address (string)
- `label` — 0 = legitimate, 1 = phishing

### 4.3 Target Size & Balance

- Aim for roughly balanced classes (~50/50 phishing vs legitimate) to avoid model bias.
- Reference scale from literature: ~700K–900K total URLs is a reasonable target (can start smaller, e.g., 100K–200K, for feasibility within project timeline).

### 4.4 Preprocessing Steps

1. Drop nulls/duplicates.
2. Do **not** strip punctuation/special characters (they carry signal for phishing detection).
3. Balance classes (undersample majority / oversample minority as needed).
4. Label and shuffle before train/val/test split.
5. Stratified split (e.g., 75/15/10 or 70/15/15) to preserve class ratio across splits.

---

## 5. Feature Set (Supplementary to BERT Embeddings)

### Lexical / Address-Bar Features
- URL length, hostname length, path length
- Count of digits, alphabets, punctuation
- Presence of IP address instead of domain
- Presence of `@` symbol
- Presence of `//` redirection outside protocol
- Use of URL shortening services
- Hyphen (`-`) in domain (prefix/suffix)
- `http`/`https` appearing inside domain name (deceptive)

### Domain-Based Features
- DNS record presence
- WHOIS domain age
- Domain expiration window
- Website traffic/popularity signal

### Bag-of-Letters (Character-Level Counts)
- `nb_hyphens`, `nb_at`, `nb_qm`, `nb_and`, `nb_eq`, `nb_or`, etc.

### Anomaly Detection Derived Features
- `isolation_forest_anomaly_score`
- `one_class_svm_anomaly_flag`
- `statistical_outlier_score` (Z-score based)
- `reconstruction_error` (from autoencoder)
- `loss_gradient` (rate of change of reconstruction error)
- `encoded_feature_variability` (variance in autoencoder latent space)

---

## 6. Model Configuration (Reference Hyperparameters)

Based on closest literature reference (BERT-LSTM fusion approach):

| Parameter | Value |
|---|---|
| Base Model | bert-base-uncased (or CharacterBERT if feasible) |
| Attention Dropout | 0.1 |
| Hidden Activation | GELU |
| Hidden Layer Dropout | 0.1 |
| Max Position Embeddings | 512 |
| Optimizer | Adam (lr ≈ 2e-5) |
| Loss Function | Binary Cross-Entropy |
| Batch Size | 32 |
| Epochs | 10–50 (monitor for overfitting via val loss) |

---

## 7. Evaluation Metrics

- **Accuracy** — overall correctness
- **Precision** — TP / (TP + FP) — minimize false alarms
- **Recall** — TP / (TP + FN) — minimize missed phishing
- **F1-Score** — harmonic mean of precision & recall
- **ROC-AUC** — overall discriminative ability
- **Confusion Matrix** — full breakdown of TP/TN/FP/FN
- **TPR @ low FPR** (e.g., TPR at 0.01% FPR) — important for production-realistic evaluation (per URLTran paper methodology), optional stretch goal

**Target benchmarks from literature** (for context, not guaranteed):
- Accuracy: 95–98%
- Precision: ~97–98%
- Recall: ~94–97%
- ROC-AUC: ~0.99

---

## 8. Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.x |
| DL Framework | PyTorch (with HuggingFace Transformers for BERT) |
| ML/Anomaly Detection | scikit-learn (Isolation Forest, One-Class SVM, StandardScaler) |
| Data Handling | Pandas, NumPy |
| Tokenization | HuggingFace Tokenizers / BERT WordPiece |
| Visualization | Matplotlib, Seaborn |
| Environment | Google Colab / Local (GPU recommended) or Jupyter |
| Dataset Ingestion | `requests`/`urllib` for downloading Tranco/PhishTank/URLhaus feeds |

---

## 9. Suggested Project Folder Structure

```
phishing-url-detection/
├── data/
│   ├── raw/                  # Downloaded Tranco, PhishTank, URLhaus files
│   ├── processed/            # Cleaned, merged, labeled CSV
│   └── splits/                # train.csv, val.csv, test.csv
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_anomaly_detection.ipynb
│   ├── 05_bert_lstm_model.ipynb
│   └── 06_evaluation.ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── anomaly_detection.py
│   ├── model.py               # BERT + LSTM architecture
│   ├── train.py
│   └── evaluate.py
├── models/                    # Saved model checkpoints
├── outputs/                   # Plots, confusion matrix, reports
├── requirements.txt
└── README.md
```

---

## 10. Development Phases / Milestones

| Phase | Task | Status |
|---|---|---|
| 1 | Dataset collection (Tranco + PhishTank + URLhaus) | Pending |
| 2 | Data cleaning, labeling, balancing | Pending |
| 3 | Lexical + domain feature extraction | Pending |
| 4 | Anomaly detection feature generation (Isolation Forest, One-Class SVM, Autoencoder) | Pending |
| 5 | BERT tokenization + fine-tuning | Pending |
| 6 | LSTM integration on top of BERT embeddings | Pending |
| 7 | Feature fusion + classifier head | Pending |
| 8 | Training & hyperparameter tuning | Pending |
| 9 | Evaluation (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) | Pending |
| 10 | Comparison against baseline (e.g., Logistic Regression / Random Forest / plain BERT) | Pending |
| 11 | Documentation, report, presentation (Review I/II/III) | Pending |

---

## 11. Key Reference Papers (Literature Base)

1. **Otieno et al. (2024)** — *Detecting Phishing URLs using the BERT Transformer Model* — ISCX-URL2016 + PhishTank, 70K URLs, 96% accuracy.
2. **Maneriker et al. (2021)** — *URLTran: Improving Phishing URL Detection Using Transformers* — Microsoft telemetry data, BERT/RoBERTa, TPR@FPR=0.01% = 86.8%.
3. **Sanwal & Ozcan** — *A Hybrid Phishing Detection Model Based on Transformer CharacterBERT from URLs* — PhishTank, CharacterBERT + DNN, 98.41% accuracy.
4. **NomuIIa (2024)** — *Advancing Phishing Protection: Employing Sophisticated Methods for Precise URL Evaluation* (SJSU Master's Project) — 822K URLs (URLhaus, OpenPhish, PhishTank, UCI repo), BERT-LSTM + Isolation Forest + One-Class SVM + Autoencoder, Accuracy 97%, Precision 98.21%, Recall 96.49%, ROC-AUC 0.993. **(Closest architectural match to this project.)**
5. **Aguirre & Salazar (2025)** — *A Systematic Review of AI Techniques for Phishing Detection* — meta-analysis of 42 studies (2023–2025); confirms DL/hybrid models (CNN, LSTM, TCN, BERT-hybrids) consistently outperform classical ML on complex/unstructured data.

---

## 12. Notes for Implementation Assistant (Antigravity)

- Prioritize using **raw URL strings** as primary model input — do not default to pre-extracted feature CSVs, since BERT tokenization requires text.
- Anomaly detection features should be generated as **auxiliary/supplementary features**, fused with BERT+LSTM embeddings before the final classifier — not used as a standalone model.
- Keep preprocessing modular (separate scripts per step) so guide/reviewers can inspect intermediate outputs (Review I/II/III checkpoints).
- Class balance must be checked and enforced after merging Tranco (legitimate) with PhishTank + URLhaus (phishing).
- Include baseline comparison models (e.g., plain Logistic Regression on lexical features, or plain BERT without LSTM/anomaly fusion) to demonstrate the value-add of the proposed hybrid architecture — this strengthens the academic contribution.
- Codebase should run in Google Colab (GPU) as a fallback if local compute is insufficient — batch size/epoch defaults should be adjustable for compute constraints.
