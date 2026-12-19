# Adversarial Robustness for Text Classification

NLP final project, option 10. How easily can small perturbations fool sentiment classifiers, and which defenses actually help?

## Overview

Neural text classifiers reach high accuracy on benchmarks such as SST-2, yet they can be fooled by perturbations that leave the meaning unchanged for a human reader: a typo (`great` → `graet`), a synonym (`terrible` → `dreadful`) or a paraphrase. This fragility matters for any deployed system (content moderation, review analysis, spam filtering) where an adversary has an incentive to evade the model.

This project builds a **robustness benchmark** for sentiment classification on SST-2. Five architectures of increasing capacity (a CNN, a BiLSTM, DistilBERT, BERT-base and RoBERTa-base) are attacked at three granularities: character-level keyboard typos (DeepWordBug-style), word-level WordNet synonyms constrained by part of speech and inflection (PWWS-style), and sentence-level back-translation paraphrases. The three attacks are implemented from scratch as black-box greedy searches; published TextAttack recipes (TextFooler, DeepWordBug, PWWS, BAE) serve as reference points.

Two defenses are compared with an undefended baseline: **random perturbation augmentation** (cheap, no model in the loop) and **adversarial training** (retraining on successful adversarial examples generated against the model itself). The experiments answer four questions: are larger pre-trained models more robust? Which attack granularity hurts each architecture most? Does robustness cost clean accuracy? Do adversarial examples transfer between models?

Hyper-parameters are chosen on the dev set. Results are averaged over 3 seeds (1 seed for BERT and RoBERTa, compared with McNemar tests instead), with bootstrap confidence intervals, McNemar significance tests and a categorized analysis of more than 100 errors. The technical report is [`report.pdf`](report.pdf) (LaTeX source in `report/`).

## Installation

**Prerequisites:**

- Python 3.11+ (tested with 3.13)
- CUDA GPU recommended for transformers (Google Colab T4 is enough); CNN/LSTM run on CPU
- ~3 GB of disk for models and data

**Setup:**

```bash
git clone https://github.com/AmineBenbachir/nlp-adversarial-robustness.git
cd nlp-adversarial-robustness
pip install -r requirements.txt
pip install -r requirements-attack.txt        # optional: TextAttack recipes + semantic similarity
python -m nltk.downloader wordnet averaged_perceptron_tagger_eng stopwords omw-1.4
python data/scripts/download_data.py --dataset sst2
pytest -q                                     # 21 unit tests, about 1 min, no GPU needed
ruff check .                                  # PEP 8 + docstring checks (config in pyproject.toml)
```

Trained CNN and BiLSTM models are included in `models/checkpoints/`, so the demo works right after cloning. Transformer checkpoints (250 to 500 MB) are too large for GitHub: retrain one with `python -m src.training --config configs/distilbert.yaml` (about 6 min per seed on a Colab T4), or share it through the Hugging Face Hub with `src/hub.py` (`upload` / `download`).

On Colab, open `notebooks/01_run_on_colab.ipynb`. It keeps Colab's preinstalled packages and only adds the missing ones (`requirements-colab.txt`), then saves checkpoints to Google Drive.

## Dataset

**SST-2** (Stanford Sentiment Treebank, binary; Socher et al., 2013), from the Hugging Face Hub `stanfordnlp/sst2`. The texts are movie-review sentences labelled positive or negative.

| Split | Source | Size | Positive |
|---|---|---|---|
| train | official train minus dev (stratified, seed 42) | 63,981 | 55.8 % |
| dev | 5 % of official train | 3,368 | 55.8 % |
| test | official **validation** set (the official test labels are hidden) | 872 | 50.9 % |

- **Preprocessing:** whitespace normalization only. SST-2 is already lower-cased and tokenized. The CNN/LSTM use a regex tokenizer and a 20k-word vocabulary (`min_freq=2`). The transformers use their own subword tokenizers. `max_len=64`.
- **Statistics:** `notebooks/exploration.ipynb` computes lengths, class balance, out-of-vocabulary rate, and the share of sentences with negation or contrast.
- **Note:** the training set contains sub-sentence phrases, while the test set contains full sentences only.
- **Second dataset (optional):** AG News, 4 classes (`--dataset ag_news`).

## Model Architecture

| Model | Description | Params |
|---|---|---|
| `TextCNN` (`models/baseline.py`) | Embeddings (128) → parallel Conv1d (kernels 3/4/5, 100 filters) → max-pool → dropout 0.5 → linear | ~2.7 M |
| `BiLSTM` (`models/baseline.py`) | Embeddings (128) → 1-layer BiLSTM (128 per direction, packed sequences) → final states → linear | ~2.8 M |
| DistilBERT (`models/advanced.py`) | `distilbert-base-uncased` + classification head, fine-tuned | 66 M |
| BERT (`models/advanced.py`) | `bert-base-uncased` + classification head, fine-tuned | 110 M |
| RoBERTa (`models/advanced.py`) | `roberta-base` + classification head, fine-tuned | 125 M |

All models share one interface, `models/utils.py::TextClassifier` (`encode` → `logits` → `predict_proba`). This is what allows the same attack and defense code to target every architecture.

**Hyperparameter tuning** (`python -m src.experiments --sweep`, grids in `configs/experiments.yaml`, results in `results/hparam_search.csv`):

- **CNN:** learning rate ∈ {5e-4, 1e-3, 2e-3} × embedding size ∈ {128, 300}.
- **BiLSTM:** learning rate ∈ {5e-4, 1e-3, 2e-3} × hidden size ∈ {128, 256}.
- **DistilBERT:** learning rate ∈ {1e-5, 2e-5, 3e-5, 5e-5} (on 20k training sentences to save compute); fixed: 3 epochs, batch 32, warmup 10 %, weight decay 0.01, fp16. BERT and RoBERTa reuse the DistilBERT setting.
- **Selection:** on dev accuracy only (the test set is never used for choices), with early stopping (patience 2 to 3).

Any value can also be overridden from the command line, e.g. `--set train.lr=3e-5`.

## Training

Provide command to train the model:

```bash
python -m src.training --config configs/cnn.yaml                  # 3 seeds by default (42, 43, 44)
python -m src.training --config configs/distilbert.yaml --seed 42 --set train.lr=3e-5
python -m src.training --config configs/distilbert_advtrain.yaml  # with adversarial training
python -m src.experiments --sweep                                 # hyper-parameter search (dev set)
python -m src.experiments                                         # the whole plan (configs/experiments.yaml), resumable
python -m src.experiments --transfer                              # transfer matrix between models
```

On Colab, `notebooks/01_run_on_colab.ipynb` runs these steps in order, with time estimates.

**Defenses** (`defense:` section of a config):

- `augment`: adds randomly perturbed copies of 20k training sentences (typos and/or synonyms, 15 % of the words).
- `adversarial`: train → attack 2k to 5k training sentences with the trained model → retrain from scratch on train + successful adversarial examples.

Each run writes `models/checkpoints/<name>_seed<seed>/` containing:

- the model weights;
- the resolved config;
- `metrics.json` (dev/test accuracy, macro-F1, confusion matrix, timings, parameter count);
- `test_predictions.csv`.

## Evaluation

```bash
python -m src.evaluation --run models/checkpoints/distilbert_sst2_seed42 --attacks char synonym backtranslation ta_textfooler --n 500
```

**Metrics and why:**

| Metric | Why |
|---|---|
| Clean accuracy, macro-F1 | Standard performance; macro-F1 accounts for the slight class imbalance |
| **Adversarial accuracy** | Share of test examples still correctly classified after the attack. This is the main robustness metric |
| **Attack success rate** | Share of correctly classified examples that the attack flips. Comparable across models with different clean accuracy |
| Perturbation rate | Share of words changed. An attack that rewrites half the sentence is not a meaningful threat |
| Queries per example | Attack cost; a realistic adversary has a limited query budget |
| Semantic similarity (SBERT cosine) | Checks that adversarial texts keep the meaning (`--similarity`, on by default in the plan) |
| Transfer rate | Share of adversarial examples found on model A that also fool model B (`--transfer`) |

**Statistics:**

- **Across seeds:** mean ± std and 95 % t-interval.
- **Within a run:** bootstrap 95 % CI on adversarial accuracy.
- **Between two models or defenses** on the same attacked examples: McNemar test (`src/evaluation.py`).

**Ablations** (`configs/experiments.yaml`):

1. **Defense:** none vs augmentation vs adversarial training.
2. **Attack granularity:** char vs word vs sentence.
3. **Perturbation budget:** 10 / 20 / 30 % of the words.
4. **Architecture/capacity:** CNN → LSTM → DistilBERT → BERT → RoBERTa (with the clean accuracy / robustness trade-off).

**Results** (SST-2 test set, 500 attacked sentences, word budget 20 %; mean over 3 seeds, 1 seed for BERT and RoBERTa; full table in `results/summary.csv`):

| Model | Defense | Clean acc. | Adv. acc. (char) | Adv. acc. (synonym) | Adv. acc. (TextFooler) | Adv. acc. (back-transl.) |
|---|---|---|---|---|---|---|
| CNN | none | 81.1 % | 24.5 % | 36.3 % | | |
| CNN | augmentation | 80.2 % | 23.3 % | 40.3 % | | |
| CNN | adversarial training | 81.4 % | 27.2 % | 37.9 % | | |
| BiLSTM | none | 81.9 % | 27.7 % | 37.1 % | | |
| DistilBERT | none | 90.6 % | 18.1 % | 54.9 % | 4.1 % | 89.1 % |
| DistilBERT | augmentation | 90.1 % | 22.5 % | 57.2 % | | |
| DistilBERT | adversarial training | 91.4 % | 19.2 % (± 7.8) | 56.2 % | 4.3 % | 90.8 % |
| BERT-base | none | 92.6 % | 18.4 % | 59.2 % | | |
| RoBERTa-base | none | **93.8 %** | 21.8 % | **62.0 %** | | |

**Key findings:**

- **Accuracy is not robustness.** Typos bring every model below 28 %. The three transformers (18 to 22 %) are *less* robust to typos than the CNN and BiLSTM trained from scratch (24 to 28 %), because a typo breaks the subword tokenization. Against synonyms, robustness grows with pre-training and size (DistilBERT 54.9 → BERT 59.2 → RoBERTa 62.0 %; RoBERTa vs DistilBERT, McNemar p < 0.001).
- **Defenses help a little, on the attack they were trained for.** Augmentation improves DistilBERT under typos (+4.4 pts, p = 0.002); adversarial training improves the CNN under typos (+2.7 pts, p = 0.03) but is unstable for DistilBERT across seeds.
- **Many "successful" attacks are not valid.** Hand-labelling 120 successful attacks shows that 51 % change the meaning (89 % for TextFooler, despite its 95 % success rate). Attack success rates alone overstate fragility.
- **Attacks transfer between similar models:** 43 to 56 % between DistilBERT and BERT (RoBERTa is the hardest target, 7 to 29 %), 37 to 46 % between CNN and BiLSTM, but only 7 to 15 % from the small models to the transformers.
- **Clean errors:** among 81 DistilBERT errors, negation and contrast account for 44 %; the 10 label-noise cases all have confidence > 0.95.

All tables and figures of the report are produced by `notebooks/analysis.ipynb`. The error analysis (`src/error_analysis.py`) pre-categorizes errors automatically (negation, contrast, part of speech of the changed word, number of changes); 120 successful attacks are then checked by hand. Full discussion in [`report.pdf`](report.pdf).

## Demo

```bash
python app.py        # http://localhost:7860
```

The Gradio app has three tabs:

1. **Predict:** confidence scores, inference time, parameter count, model size.
2. **Attack:** runs a live typo or synonym attack with an adjustable budget and highlights the changed words.
3. **Transfer:** checks whether the adversarial sentence also fools the other trained models.

It also offers example inputs and handles invalid input (empty, too long, no words).

## Docker

```bash
docker build -t nlp-project .
docker run -p 7860:7860 nlp-project
# or with models trained elsewhere:
docker run -p 7860:7860 -v "$PWD/models/checkpoints:/app/models/checkpoints" nlp-project
```

The image is CPU-only (PyTorch CPU wheel), runs as a non-root user with a health check, and ships the CNN and BiLSTM models committed in the repository.

## Project Structure

```
project/
├── data/
│   ├── raw/                     # original HF splits (written by the download script)
│   ├── processed/               # train/dev/test CSVs (text, label)
│   └── scripts/download_data.py
├── models/
│   ├── baseline.py              # TextCNN, BiLSTM
│   ├── advanced.py              # Hugging Face transformer classifier
│   ├── utils.py                 # TextClassifier interface, factory, seeding
│   └── checkpoints/             # trained runs (git-ignored)
├── src/
│   ├── preprocessing.py         # tokenizer, vocabulary, dataset loading
│   ├── training.py              # training loop + defenses
│   ├── evaluation.py            # metrics, bootstrap CI, McNemar, attack evaluation
│   ├── inference.py             # prediction helpers
│   ├── attacks.py               # char / synonym / back-translation attacks + TextAttack wrapper
│   ├── defenses.py              # augmentation, adversarial example generation
│   ├── error_analysis.py        # automatic pre-categorisation of errors
│   ├── experiments.py           # tuning, full plan, transfer matrix, aggregation
│   ├── hub.py                   # upload/download transformer runs (Hugging Face Hub)
│   └── config.py                # YAML configs with inheritance and overrides
├── notebooks/
│   ├── 00_feasibility_textattack.ipynb
│   ├── 01_run_on_colab.ipynb
│   ├── exploration.ipynb
│   └── analysis.ipynb
├── configs/                     # config.yaml (defaults) + one file per experiment
├── tests/test_model.py
├── results/                     # aggregated tables and figures (used in the report)
├── report/                      # LaTeX source of the report (report.tex, references.bib)
├── app.py
├── Dockerfile
├── requirements.txt             # + requirements-attack.txt (TextAttack, SBERT), requirements-colab.txt
├── pyproject.toml               # ruff (PEP 8, docstrings) configuration
├── README.md
└── report.pdf
```

## Future Work

- **Certified defenses:** interval bound propagation (Jia et al., 2019) for provable robustness to synonym substitutions.
- **Spelling-correction front-end:** a robust word-recognition defense against typos (Pruthi et al., 2019).
- **Better semantic constraints:** sentence-encoder similarity during the search (TextFooler-style), plus a human validation study of adversarial examples.
- **Wider coverage:** larger models (DeBERTa, instruction-tuned LLMs as zero-shot classifiers) and other tasks (AG News, MNLI).

## References

1. Socher et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.* EMNLP.
2. Kim (2014). *Convolutional Neural Networks for Sentence Classification.* EMNLP.
3. Hochreiter & Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation.
4. Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
5. Sanh et al. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
6. Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
7. Goodfellow, Shlens & Szegedy (2015). *Explaining and Harnessing Adversarial Examples.* ICLR.
8. Gao et al. (2018). *Black-box Generation of Adversarial Text Sequences to Evade Deep Learning Classifiers* (DeepWordBug). IEEE S&P Workshops.
9. Ebrahimi et al. (2018). *HotFlip: White-Box Adversarial Examples for Text Classification.* ACL.
10. Alzantot et al. (2018). *Generating Natural Language Adversarial Examples.* EMNLP.
11. Ren et al. (2019). *Generating Natural Language Adversarial Examples through Probability Weighted Word Saliency* (PWWS). ACL.
12. Jin et al. (2020). *Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment* (TextFooler). AAAI.
13. Garg & Ramakrishnan (2020). *BAE: BERT-based Adversarial Examples for Text Classification.* EMNLP.
14. Morris et al. (2020). *TextAttack: A Framework for Adversarial Attacks, Data Augmentation, and Adversarial Training in NLP.* EMNLP Demos.
15. Morris et al. (2020). *Reevaluating Adversarial Examples in Natural Language.* Findings of EMNLP.
16. Iyyer et al. (2018). *Adversarial Example Generation with Syntactically Controlled Paraphrase Networks.* NAACL.
17. Jia et al. (2019). *Certified Robustness to Adversarial Word Substitutions.* EMNLP.
18. Pruthi, Dhingra & Lipton (2019). *Combating Adversarial Misspellings with Robust Word Recognition.* ACL.
19. Sennrich, Haddow & Birch (2016). *Improving Neural Machine Translation Models with Monolingual Data* (back-translation). ACL.
20. Tiedemann & Thottingal (2020). *OPUS-MT: Building Open Translation Services for the World.* EAMT.
21. Miller (1995). *WordNet: A Lexical Database for English.* Communications of the ACM.
22. Dietterich (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation.
23. Reimers & Gurevych (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP.
