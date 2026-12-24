# Mapping Artificial Intelligence in Supply Chain Management
## Screening Sensitivity, Topic Stability and Evidence for Production Decisions

Mohammad A. Alshehri and Abdulaziz E. Alotaibi • University of Jeddah • Release 2.0.0

[Open in Colab](https://colab.research.google.com/github/m-alshehri/AI-SCM-Reproducibility/blob/v2.0.0/Reproduce.ipynb) · [Download source ZIP](https://github.com/m-alshehri/AI-SCM-Reproducibility/archive/refs/tags/v2.0.0.zip)

Use Runtime → Run all in a fresh CPU session. Select the source ZIP or IJPR_supplement_v5.zip at the upload prompt. The notebook reads only named, checksum-verified derived files. No private texts are needed. For local verification, extract the release, install requirements.txt in a fresh environment and run Reproduce.ipynb from its root. Use the citation metadata and version-specific Zenodo DOI.

### What changed

The retrieved records, initial decisions and archived reference partition are unchanged. After examining the original results, we chose the 702 records through 2025 for the main association analysis and retained 2026 as a sensitivity comparison. Seven technique categories replace six. We require the machine learning phrase, separate deep or specific architecture terms from other neural terms and examine indirect decision cues. Earlier 30-test tables remain in data for provenance. Their Deep learning label pools neural networks of unspecified depth. Use revision/tests.csv for revised results. Counts measure language, not interventions or decision quality.

### Public checks

- verify.py reproduces the earlier eligibility, period comparisons, annual slopes and 90 historical association checks. Its decision counts are from the separate, broader task dictionary. data/design.json contains the search query, original regular expressions and semantic contrast texts. The three eligibility procedures are the original hybrid screen and the BGE and E5 alternatives. No human criterion labels are provided.
- audit2.py contains the new regular expressions and recomputes sensitivity analyses from revision/flags.csv. Use a fresh workspace without broad.jsonl for public checks. tests.csv reports the observed and mean permuted counts plus p and within-family q. coverage.csv distinguishes strict, time and task cues. The neural_deep column means the broad neural group only for the legacy rule. logistic.csv contains odds ratios and model-based intervals.
- split is the revised rule. context allows contextual uppercase ML. bare allows case-insensitive ML. legacy uses both original ML and pooled neural definitions. through25 includes all primary records through 2025, recent uses 2021–25 and all includes 2026. majority, BGE, E5, both (intersection), lexical, nonreview and omitWeak use years through 2025. omitWeak drops named groups with original mean J below .50 and keeps abstentions. majorityAll includes the entire export window under majority voting.
- scenarios.csv reports one row per fit. A includes all 1,010, B omits 2026, C omits reviews and D omits both. labels.csv keys each assignment by original spreadsheet row. A blank means outside that fit and -1 means unassigned. The assignment IDs are local. matches.csv maps original IDs to refit groups using 80% membership and 20% term overlap. Changes are percentage points between 2021–23 and 2024–25. terms.csv lists ten weighted unigrams per archived topic and the two closest DOI-bearing records. The original name for topic 0 is retained in the historical data.
- plots2.py produces Figures 2–4 as vector PDFs and checks the coordinates of every interval. Figure 1 is conceptual. All source text, author worksheets, vectors and private notebooks are excluded.

### Licensed reconstruction

Only in an authorised private workspace, place the matching original WOS.xls export next to the scripts. Install xlrd==2.0.2 and the modelling dependencies recorded in data/versions.txt and revision/environment.txt. Run prepare.py first. Check the original SHA-256 guard. The original query and dates cannot reconstruct the same database snapshot or row order. refit.py contains the original model workflow including the frozen decisions on 85 referrals. It is separate from the new checks and can print source material. Never share private logs. For the revised checks run scenarios.py, audit2.py and plots2.py from the release root in that order. decision_audit.py regenerates the separate decision-context audit and writes a private worksheet. Do not publish regenerated local files containing texts. A new export needs fresh screening. Software and hardware differences can change individual partitions.

### Rights and transparency

The [MIT licence](LICENSE-code.md) covers original code only. Derived results are available for inspection and verification with all applicable rights reserved. No open redistribution licence is granted for results or third-party content. AI assistance included screening support, software, interpretation, visualisation and writing. The article explains the scope and limitations.
