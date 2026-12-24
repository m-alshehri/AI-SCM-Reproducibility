# AI in supply chain management · Reproducibility package

[Open version 1.1.0 in Google Colab](https://colab.research.google.com/github/m-alshehri/AI-SCM-Reproducibility/blob/v1.1.0/Reproduce.ipynb) · [Download the versioned ZIP](https://github.com/m-alshehri/AI-SCM-Reproducibility/archive/refs/tags/v1.1.0.zip)

**Mohammad A. Alshehri and Abdulaziz E. Alotaibi · University of Jeddah**

Version 1.1.0 accompanies *Mapping Artificial Intelligence Research in Supply Chain Management: Topic Trends and Evidence for Production Decisions*. The files support independent checks of the computational review. No paper text, WoS export, document embeddings, private notebook outputs or photographs are distributed.

## Start with the public verification notebook

1. Download the source ZIP for this version. Keep it zipped. Open the extracted copy of [Reproduce.ipynb](Reproduce.ipynb) in [Google Colab](https://colab.research.google.com/) using File → Upload notebook, or open it from the repository using the GitHub tab.
2. Choose a fresh CPU runtime and Run all. When asked for data, select the original ZIP, or use the manuscript supplement IJPR_supplement_v4.zip. The notebook accepts only the 28 named data files with matching checksums. Do not supply the private Excel workbook.
3. Check the final confirmation and the three SVG charts. The notebook contains no saved results. The charts use the archived data underlying Figures 2–4, with a simplified layout. Figure 1 is conceptual.

For a local check, extract the release, change to its root directory and use a fresh Python environment. The numerical checks were exercised with Python 3.12, NumPy 2.3.5 and pandas 2.2.3.

```sh
python -m pip install -r requirements.txt
python verify.py
python figures.py
```

## What is checked

| Research question | Checks and scope |
| --- | --- |
| RQ1 · Topic map | Verify screening decisions, membership counts and annual cross-tabs. The seed comparisons in the CSV files are archived outputs. |
| RQ2 · Time | Recompute 16 changes in shares, adjust the archived Fisher p-values and reproduce annual permutation slopes with 9,999 draws. The primary window ends in 2025. The second includes partial 2026. Confidence intervals are archived. |
| RQ3 · Decision content | Count joint technique, function, level and target mentions using the released binary indicators. |
| RQ4 · Co-mentions | Repeat 4,999 within-period permutations for each of three samples. Compare observed counts, expectations and Benjamini–Hochberg adjusted values with all 90 archived comparisons. |

Expected counts are 1,077 cleaned records, 1,010 primary inclusions, 816 assigned records and 993 majority inclusions. The majority sample through 2025 contains 691 records. Agreement between screening models is not a measure of accuracy against human judgements.

## Reading the data

- [design.json](data/design.json) contains the Core Collection search, term dictionaries, model identifiers, revisions for the two additional encoders and contrast prompts. No other search filters were applied. Author keywords are used to audit retrieval only. The semantic inputs were cleaned titles and abstracts.
- [indicators.csv](data/indicators.csv) uses the row position in the original export as its key. This is not a persistent publication identifier. The first data row is 2. Primary, BGE, E5 and vote indicate inclusion. AI and SCM columns store signed margins. Border marks the 85 referred cases. Literal marks the narrower TI/AB subset. After is a topic ID, with -1 for abstention and blank for primary exclusion. T, F, L and O mark technique, function, level and target terms. Multiple labels can occur in one record.
- scope_audit covers all 1,106 exported rows. Five retraction-related records, four missing abstracts, eleven editorial records, eight future-year entries and one repeated text were excluded before screening. Primary screening retained 992 initial matches and 18 of 85 referrals.
- topic_names maps the primary partition. The unassigned records remain in the denominators. annual, revised_period_counts, complete_period_change and trends files use publication year. Year 2026 is incomplete. Topic identifiers are specific to each partition.
- primary_pairs, vote, vote_to25 and audit files contain the co-mention tests. The first two columns are technique and function. The null model preserves period frequencies and the joint pattern of functions. Associations describe publication language, not causal or operational effects.
- reference_metrics, replication_metrics, tuning_all, transition, alternate_partitions, topic_overlap and stability_by_topic describe model comparisons. IJPR_topics lists journal-subset assignments. DOI_check records bibliographic checks, not identifiers for this software.

## Optional private refit

The optional scripts are a cleaned extraction of the research workflow. The public verification does not require a refit. Use an isolated private working directory and an independently authorised copy of the exact original WOS.xls export (savedrecs sheet) dated 22 December 2026. Never commit that directory or its outputs. Only use a runtime permitted by your data licence.

Consult [versions.txt](data/versions.txt) for the modelling environment. Install the corresponding CPU packages and matplotlib, seaborn and threadpoolctl. Access to the public model weights on Hugging Face is required. Run `python prepare.py` then `python refit.py` in the same directory. Preparation writes a private broad.jsonl. Refitting is CPU-intensive and writes local results to WoS_results. The original MiniLM revision was not frozen. Versions, hardware and stochastic optimisation can change assignments. The refit script has guard checks for the reference partition.

The original 85-case assessment involved AI-assisted contextual screening. Its row-specific decisions are replayed, not re-adjudicated. A new database search can change the records and their order. Both scripts reject an export with a different checksum. For a new study, screen afresh and re-evaluate the partitions and labels. Do not remove the guard and reuse old row decisions.

## Citation and provenance

Use the authors, title and version in [CITATION.cff](CITATION.cff). Cite the DOI of the archived release when available. AI assistance included workflow development, code, screening support, interpretation, visualisation and writing. The authors describe these uses in the manuscript. The original bibliographic content remains subject to its applicable terms.

## Rights

The [MIT license](LICENSE-code.md) covers only the original Python scripts and notebook code. The derived files in `data/` are available for inspection and verification. The authors reserve all applicable rights in those results and grant no open redistribution licence for them. Third-party rights and statutory exceptions are unaffected. No rights in Web of Science content are granted.

## Additional checks in version 1.1.0

The base topic assignments and screening decisions are unchanged. The new decision_counts.csv is a descriptive, post hoc audit of text markers. N counts records in each subset. All remaining columns count only documents with both a task and a method (pair). ML, Opt and MC denote learning, optimisation and multicriteria or fuzzy vocabulary. Compare and Metric flag comparison and performance terms. Joint requires both. Sim, Case and Field flag simulation, case or data sources, and possible field settings. None indicates the absence of all three context markers. JointContext requires Joint and one or more context markers. Groups overlap. Field terms do not establish deployment. The broader dictionary differs from the original RQ3 and RQ4 definitions.

To regenerate the tables in an authorised private workspace after prepare.py, run python decision_audit.py alongside the data folder. This also writes private row markers, a private author worksheet with blank judgements and an archive of derived outputs. Keep those local. Only aggregate additions are distributed. The worksheet combines the 85 referrals with 100 random lexical positives and provides no human labels. The public notebook checks the omission slopes in omit_year.csv and displays the archived counts. Recreating marker matches requires the original texts. Use the versioned source ZIP or IJPR_supplement_v4.zip for this notebook.
