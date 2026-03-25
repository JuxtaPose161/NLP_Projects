# Plan: PII Anonymization Lab (33_lab)

## Context
Lab 33 requires building a complete PII anonymization system with 3 tasks: detection, masking, and paraphrasing. The dataset `pii_dataset.csv` contains 13,302 English texts with BIO-tagged PII labels (NAME_STUDENT, EMAIL, PHONE_NUM, STREET_ADDRESS) and ground truth columns. No implementation code exists yet — all modules must be created from scratch.

## File Structure to Create
```
33_lab/
  data/
    pii_dataset.csv          (exists)
    sample_texts.py           # Load CSV, extract GT spans from BIO labels, sample 15 texts
  task1_pii_detection/
    __init__.py
    pii_span.py               # PIISpan dataclass
    regex_detector.py          # RegexPIIDetector
    ner_detector.py            # NERPIIDetector (spaCy en_core_web_lg)
    presidio_detector.py       # PresidioPIIDetector
    transformers_detector.py   # TransformersNERDetector (dslim/bert-base-NER)
    combined_detector.py       # CombinedPIIDetector (ensemble)
    evaluator.py               # P/R/F1 with IoU-based span matching
  task2_masking/
    __init__.py
    placeholder_masker.py      # [PERSON], [EMAIL], etc.
    faker_masker.py            # Faker synthetic replacement
    presidio_anonymizer.py     # Presidio replace/hash
    masking_evaluator.py       # PII leakage rate comparison
  task3_paraphrasing/
    __init__.py
    simple_paraphraser.py      # NLTK WordNet synonym substitution
    t5_paraphraser.py          # Vamsi/T5_Paraphrase_Paws
    backtranslation.py         # Helsinki-NLP EN↔RU
    paraphrase_evaluator.py    # BLEU, ROUGE-L, BERTScore
  pipeline/
    __init__.py
    end_to_end.py              # PIIAnonymizationPipeline
  lab33.ipynb                  # Main notebook (~35 cells)
```

## Implementation Steps

### Step 1: Dependencies
Install: `spacy`, `presidio-analyzer`, `presidio-anonymizer`, `transformers`, `faker`, `nltk`, `rouge-score`, `bert-score`, `sentencepiece`
Download: `python -m spacy download en_core_web_lg`

### Step 2: Foundation — `pii_span.py` + `data/sample_texts.py`
- **PIISpan** dataclass: `(start, end, entity_type, text, score)`
- **Ground truth extraction** from BIO labels: parse `tokens`, `labels`, `trailing_whitespace` via `ast.literal_eval`, compute char offsets, group B-/I- tags into spans, strip trailing punctuation from span text
- **Entity type mapping**: NAME_STUDENT→PERSON, PHONE_NUM→PHONE, EMAIL→EMAIL, STREET_ADDRESS→ADDRESS
- **Sample**: 15 fixed-index rows for evaluation

### Step 3: Task 1 — PII Detection (5 detectors + evaluator)
1. **RegexPIIDetector**: patterns for EMAIL, PHONE, ADDRESS, URL (skip names — too noisy for regex)
2. **NERPIIDetector**: spaCy `en_core_web_lg`, map PERSON→PERSON
3. **PresidioPIIDetector**: Presidio AnalyzerEngine, map entity types, score_threshold=0.4
4. **TransformersNERDetector**: `dslim/bert-base-NER`, aggregation_strategy="simple"
5. **CombinedPIIDetector**: union of detectors, overlap resolution by score
6. **Evaluator**: IoU≥0.5 span matching, compute per-type and micro-averaged P/R/F1

### Step 4: Task 2 — Data Masking (3 maskers + evaluator)
1. **PlaceholderMasker**: replace spans with `[ENTITY_TYPE]` tags, process right-to-left
2. **FakerMasker**: `Faker('en_US')` with seed, return `(masked_text, mapping)`
3. **PresidioAnonymizer**: operators 'replace' and 'hash'
4. **MaskingEvaluator**: PII leakage rate (search original PII in output), readability preservation

### Step 5: Task 3 — Paraphrasing (3 paraphrasers + evaluator)
1. **SimpleSynonymParaphraser**: NLTK WordNet, substitution_rate=0.3
2. **T5Paraphraser**: `Vamsi/T5_Paraphrase_Paws`, strategies: beam/sampling/diverse
3. **BackTranslationParaphraser**: Helsinki-NLP EN→RU→EN
4. **ParaphraseEvaluator**: sentence_bleu, rougeL, bert_score

### Step 6: Pipeline — `end_to_end.py`
- `PIIAnonymizationPipeline(detector, masker, paraphraser)`
- `.process(text) -> dict` with original, detected_spans, masked_text, paraphrased_variants, metrics
- `.process_random_from_dataset(seed) -> dict` loads random CSV row

### Step 7: Notebook `lab33.ipynb`
- Data exploration (shape, columns, BIO label distribution chart)
- Task 1: run all detectors on samples, P/R/F1 table, **heatmap** by entity type
- Task 2: side-by-side masking examples, leakage rate bar chart
- Task 3: paraphrase examples, BLEU/ROUGE-L/BERTScore scatter plot
- Pipeline demo: end-to-end on random row with full metrics display

## Verification
1. Run notebook cells top to bottom — all should execute without errors
2. Detection evaluator should show CombinedDetector has best F1
3. Masking evaluator should show 0% PII leakage for all strategies
4. Paraphrase evaluator should show T5 has best quality scores
5. Pipeline demo should show complete detect→mask→paraphrase flow
