# Motorway casualty severity research publication plan

Prepared 24 November 2026 for the project **Evaluating Cross-Motorway Generalizability of Machine Learning Models for Casualty Severity Prediction Using STATS19 Data**.

## 1 Decision and publication requirement

The project has a credible foundation for an empirical research article. The existing manuscript already explains the principal design and limitations carefully. It needs targeted scientific strengthening and journal-specific preparation before submission. Publication is feasible as a goal; acceptance cannot be predicted from these files or from possession of an ISSN.

**ISSN identifies a journal or other continuing publication. It is not a publisher, peer-review service, manuscript template, indexing guarantee, or certification of article quality.** The ISSN International Centre explicitly distinguishes identification from assurance of content quality [W1]. I interpret the college's stated requirement as publication in a journal carrying a valid ISSN. No particular journal has yet been identified.

Consequently, this plan distinguishes three authorities:

| Authority | What it controls | Current position |
|---|---|---|
| ISSN International Centre | Identification of the journal and its publication medium | Verify the chosen journal's identity against the ISSN record |
| The chosen journal and publisher | Scope, article type, formatting, review, disclosures, fees, copyright and submission files | Exact compliance remains pending journal selection |
| JECRC University documents | The degree project report and academic submission | Requirements reviewed; maintain a separate university report |

There are no universal ISSN requirements for page count, font, columns, number of references, minimum model accuracy, similarity percentage, AI-detector score, acceptance time or publication charge. Do not describe any suggested setting below as an ISSN rule.

## 2 Evidence inspected and scope of this audit

The local evidence included the Python source, executed notebook, README, execution records, draft manuscript, three raw CSVs, codebook file, two DfT guidance documents, and the completed run `outputs/study_20261028_140415`. The earlier partial run was not combined with the completed run. The supplied university documents and sample research-paper PDF were also read [U1-U3].

The audit reconstructed the selected cohort from the raw collision, casualty and vehicle files; checked file hashes, record keys and linkage; inspected exported split membership; and independently recalculated saved prediction metrics. It did not deserialize fitted models or refit estimators. Review of preprocessing and tuning therefore combines source inspection with saved-output checks. This does not certify the absence of every possible implementation error.

**Result: 69 defined audit checks passed.** A separate comparison also confirmed that the executable Python syntax trees in the source script and notebook match. The check count measures the scope of this audit, not a probability that the study is valid.

| Evidence check | Observed result | Interpretation |
|---|---|---|
| Raw input SHA-256 | All four recorded input hashes match | The supplied CSV and codebook bytes match the run manifest |
| Raw keys and vehicle linkage | Unique collision, casualty and vehicle keys; zero unmatched selected casualty-to-vehicle links | No observed multiplication or loss from the reconstructed join |
| Cohort | 11,181 casualties in 7,206 collisions, 2021-2025 | Saved population counts reconciled |
| Outcome | 1,618 KSI; 14.47098% overall | Positive class is fatal or serious casualty injury |
| LOMO coverage | 111,810 prediction rows | One prediction per casualty, model and feature set across 5 models and 2 sets |
| Outer predictions | Identity, labels, bounds and thresholds reconcile | Predictions correspond to the reconstructed casualties |
| Saved outer metrics | 320 values independently recalculated | Eight metrics across 40 model/set/road rows |
| Numerical difference | AP and classification metrics agree to approximately machine precision; largest Brier difference 1.43e-8 | Consistent with float/CSV precision; no change at reported four decimals |
| Split separation | No collision overlap across saved train/test boundaries in LOMO, pooled random or temporal protocols | Event-level dependence is respected at those boundaries |
| Matched comparison | Test collisions excluded from both training sets; equal training collision counts | Matched comparison is implemented as described |
| Executed notebook | 19 executed code cells; no embedded error outputs | Execution evidence exists; this is not a fresh training reproduction |
| Saved SHAP arrays | 400 by 29 per road; feature order and derived importance reconcile | Saved explanations and importance summaries are internally consistent |

Audit working files are under `tmp/publication_audit`, including the check ledger and metric reconciliation. The original data, model outputs and manuscript were not modified.

## 3 Research problem and defensible gap

### Problem statement

Suggested wording for later drafting:

"A casualty-severity model evaluated on a random sample of represented roads may not perform similarly on a motorway absent from its training data. This study evaluates the transfer of retrospective KSI classification between four British motorways while preserving collision-level grouping and separating changes in predictor information from changes in evaluation population."

The target is **recorded casualty-level KSI conditional on an already recorded injury collision**. It is not collision occurrence, exposure-adjusted motorway risk, or validated emergency triage. One collision can contribute several casualties, so the casualty is the prediction unit and the collision is the resampling and separation unit.

### What existing research already covers

The gap cannot be that machine learning, ensemble models, binary KSI classification, SHAP, probability assessment or geographic transfer have never been used for road safety.

| Prior work reviewed | Relevant established contribution | Difference to establish for this project | Evidence available in this review |
|---|---|---|---|
| Gan et al., 2020 [W5] | UK severity prediction with deep forests and classifier comparison | Road-held-out casualty evaluation rather than another algorithm leaderboard | Publisher full text reviewed |
| Le, 2026 [W6] | STATS19 collision-level KSI, LightGBM, imbalance handling, thresholding and probability/explanation assessment | Casualty unit, named motorway domains and matched-test comparison | Publisher full text reviewed |
| Zhou et al., 2026 [W7] | Cross-city STATS19 injury-severity transfer with domain-generalization meta-learning | Motorway holdout without local target-label adaptation; simpler benchmark pipelines | Publisher-indexed abstract and author-repository metadata; complete paper access still needed |
| Calibrated and Explainable Gradient Boosting, 2026 [W8] | Cross-jurisdiction evaluation, calibration and SHAP audit | Within-source motorway evaluation with a consistent casualty outcome | Publisher article inspected; distinct outcome definitions require care |

These examples establish overlap with the broad topic. They do not prove that an identical four-motorway protocol has already been published. Equally, this focused search is insufficient to establish a first-ever claim.

Suggested gap wording:

"Prior work establishes severity modelling and geographic transfer evaluation in several road-safety settings. We examine a narrower empirical question: how casualty-level KSI classifiers transfer between the M1, M4, M6 and M25 under collision-grouped validation, and how their ranking performance and probability errors change with additional retrospective collision descriptors and matched external-versus-mixed training populations."

Use this as study positioning, subject to a fuller literature comparison. Avoid asserting that earlier studies universally used flawed random splitting unless each cited study supports that statement.

### Proposed contributions

1. A transparent benchmark of five pipelines under four complete motorway holdouts, with casualty-to-vehicle linkage and collision grouping.
2. An information-set comparison of 29 core and 37 extended predictors on the same held-out casualties.
3. A companion external-versus-mixed comparison using identical test casualties, fixed selected configurations, and equal training collision counts.
4. Joint reporting of minority-class ranking, threshold behaviour and probability error, including unfavourable results.
5. A documented analysis package containing input hashes, split records, selected settings, predictions and held-out explanations.

These are empirical and reproducibility contributions. The project does not introduce a new learning algorithm. SHAP is supporting analysis rather than the central novelty claim.

### Research questions

| Question | Evidence needed | Existing support |
|---|---|---|
| RQ1 How well do models classify KSI on an unseen motorway? | Per-road LOMO AP, prevalence, uncertainty and minority-class metrics | Available |
| RQ2 What changes after adding eight collision descriptors? | Paired Extended minus Core metrics on identical cases | Point estimates available; paired difference intervals still needed for inferential claims |
| RQ3 Does access to local-road training cases improve performance under matched conditions? | Paired Mixed minus External AP with training composition reported | Available for one mixed-training draw per road |
| RQ4 Do explanations recur across roads? | SHAP magnitude and rank comparisons with their sampling limits | Available descriptively |
| RQ5 How does the pipeline perform in a later year? | Train 2021-2024, test 2025 | Available; this is a different question from unseen-road transfer |

No result direction should be built into these questions.

## 4 Findings that should determine the paper's story

The cohort contains 187 fatal, 1,431 serious and 9,563 slight casualties. Predicting every casualty as slight would achieve approximately 85.53% accuracy while detecting no KSI cases. Accuracy therefore cannot be the primary evidence of usefulness.

| Motorway | Collisions | Casualties | KSI | KSI prevalence |
|---|---:|---:|---:|---:|
| M1 | 1,929 | 3,053 | 412 | 13.49% |
| M4 | 1,152 | 1,746 | 262 | 15.01% |
| M6 | 1,823 | 2,846 | 505 | 17.74% |
| M25 | 2,302 | 3,536 | 439 | 12.42% |

The following are equally weighted averages of four motorway scores, not metrics calculated on pooled predictions.

| Pipeline | Core AP | Extended AP | Core macro-F1 | Core Brier | Extended Brier |
|---|---:|---:|---:|---:|---:|
| Dummy | 0.1467 | 0.1467 | 0.4604 | 0.1255 | 0.1255 |
| Logistic regression | 0.3107 | 0.3509 | 0.5915 | 0.1165 | 0.1132 |
| Random forest | 0.3163 | 0.3495 | 0.5929 | 0.1169 | 0.1144 |
| XGBoost | 0.3136 | 0.3577 | 0.5915 | 0.1162 | 0.1123 |
| CatBoost | 0.3171 | 0.3481 | 0.5974 | 0.1161 | 0.1561 |

Interpretation:

- Learned-model core AP exceeds the constant-score reference on every held-out road. The highest and lowest learned-model road means differ by only about 0.0063. This does not demonstrate a generally superior algorithm.
- Extended AP increases in all 16 learned-model-by-road comparisons, by 0.0127 to 0.0693. This is a descriptive finding until paired uncertainty is added. Configurations can also change between feature sets, so it is a comparison of complete tuned pipelines.
- Extended CatBoost has worse mean Brier than the dummy despite improved within-road AP. Its M1 and M4 Brier scores are approximately 0.1835 and 0.2081. Both selected configurations use class balancing; this is a plausible diagnostic lead, not a proven explanation.
- CatBoost's core AP mean is 0.3171 but its pooled outer AP is 0.3090. Extended AP is 0.3481 by road mean and 0.2776 pooled. Pooling probabilities from differently fitted models changes the interpretation and can expose differences in probability scales.
- Mixed minus External AP averages are -0.0036 for logistic regression, -0.0004 for random forest, -0.0080 for XGBoost and -0.0061 for CatBoost. All 16 learned-model paired intervals include zero. The current evidence does not show a clear local-training advantage, and does not establish equivalence or the absence of geographic effects.
- In the 2025 temporal test, learned-model AP is 0.3152-0.3344 against prevalence 0.1633. All four roads occur in earlier training data, so this is not a joint unseen-road/future-year test.

Suggested central result wording:

"Predictive ranking transferred above the prevalence reference across the four studied motorways. Additional retrospective collision descriptors improved within-road AP, while probability error did not improve uniformly. The matched comparison did not resolve a consistent advantage from including local-road training cases under the evaluated configurations."

## 5 Technical risks and required follow-up

### Priority A Before submission

**A1 Freeze the scientific protocol.** Preserve run 20261028_140415 as the existing benchmark. Record the source/notebook hashes, data hashes, selected features, outcomes, tuning budget, thresholds, seeds and metric definitions. Existing test results have already been seen. Any new tuning, calibration, feature selection or protocol changes must be identified as exploratory; a stronger confirmatory claim would require a genuinely untouched evaluation population. Do not call the study preregistered or independently prespecified without dated evidence.

**A2 Strengthen uncertainty reporting.** The existing 300 collision-cluster bootstrap replicates are an initial estimate. Recompute intervals with at least 2,000 replicates and inspect endpoint stability; use more if needed. This is a project recommendation, already suggested by the source, not an ISSN minimum. Point-estimate models need not be retrained merely to bootstrap their saved test predictions. Save the bootstrap seed, successful replicate count, resampling unit and percentile definition.

Add paired collision-bootstrap intervals for Extended minus Core AP and, where discussed, for Brier differences. Use identical resampled collision weights for each prediction pair. Do not infer a model difference from overlap or non-overlap of separate CIs. If making many formal superiority claims, declare primary contrasts and a multiplicity approach; otherwise explicitly retain descriptive comparisons. Current conditional CIs do not include model selection, retraining or the sampling of roads.

**A3 Address severity-recording heterogeneity.** Injury-based reporting accounts for approximately 75.79% of M1, 17.58% of M4, 84.75% of M6 and 84.45% of M25 casualties. This is a substantial potential label-comparability issue. Excluding recording flags from predictors does not remove differences in how targets were recorded. DfT documents this issue [W2].

As the first sensitivity analysis, evaluate saved predictions within reporting strata and report their supports and uncertainties. Then assess feasibility of a complete injury-based-only refit using the same feature sets and validation logic. M4 has only 307 injury-based casualties, so estimates may be unstable and the restricted population changes the estimand. Do not quietly substitute a restricted run for the full-cohort primary analysis. Do not threshold DfT adjustment probabilities into invented individual ground-truth labels; the supplied adjustment guidance describes their use in aggregate estimation.

**A4 Complete source-release provenance.** The hashes identify the local bytes, but record the original download date and release/revision information if recoverable. The current official page identifies final 2025 data and describes corrections affecting junction detail and restricted-lane location [W2]. Both variable groups matter to this study. Check whether the archived input release includes relevant corrections; if historical provenance cannot be recovered, say so. A filename alone is insufficient proof of a revision state.

**A5 Retain probability failures.** Inspect reliability diagrams and prediction distributions for weighted fits, particularly extended CatBoost on M1/M4 and the pooled-random logistic model, whose Brier is approximately 0.2198. Brier measures probability error; it does not isolate calibration from discrimination. Calibration intercept and slope can be added descriptively with uncertainty. Any recalibrator intended to improve predictions must be trained only within training data and evaluated under a clearly labelled revised protocol.

**A6 Complete the literature and reference audit.** Add current geographic-transfer work, particularly Zhou et al. [W7], and compare unit of analysis, local target-label access, domains, predictors, validation and metrics. Retrieve complete papers where only abstracts were available. Check all 16 current references for metadata, support for the associated sentence, and any corrections or retractions. The four links in `links.txt` are starting points, not an exhaustive literature review. Do not compare published accuracy directly with this study's AP.

**A7 Complete the submission declarations.** Obtain real author order, affiliation, corresponding email, contribution roles, funding, competing interests and the applicable ethics statement. The draft currently lacks explicit funding, competing-interest, author-contribution and AI-use sections. Confirm the university's position on secondary analysis of public anonymized records; never invent ethics approval or an exemption. Explain actual AI assistance according to the eventual journal policy. Do not make unsupported statements that every author has approved the manuscript.

### Priority B High-value strengthening if resources permit

| Analysis | Why it helps | Design constraint |
|---|---|---|
| Repeat matched mixed-training samples | The current result uses one random training composition per road | Prespecify seeds; report training variation separately from test-bootstrap uncertainty |
| Inner geographic validation | Grouped inner folds can favour performance within represented roads | Within each outer training set, validate by one of its three roads; report as a sensitivity analysis |
| Joint geographic and temporal holdout | More closely represents use on an unseen motorway in a later year | Hold out both the target road and latest year from training; retain training-only tuning |
| Subgroup error analysis | Aggregate results can conceal weak detection | Report support, AP/prevalence, recall and uncertainty by age, sex and casualty type; avoid conclusions on sparse groups |
| Feature availability ablation | Clarifies dependence on retrospective casualty/event descriptors | Define an explicit information time and allow-list before fitting; do not relabel the existing core set as prospective |
| More motorway domains | Strengthens geographic evidence | Choose eligibility rules before inspecting new-road results; preserve domain-level reporting |
| Stability of SHAP summaries | Only 400 cases per road are currently explained | Vary held-out sampling reproducibly; do not use explanatory rankings to select features using test labels |

These additions should be chosen for a research question, not simply to enlarge the paper. A deep-learning model or a three-class extension is not automatically needed. There are only 187 fatal casualties; binary KSI remains a defensible primary scope.

## 6 Metrics and statistical reporting plan

There is no ISSN-mandated accuracy or significance threshold. A metric must match the target and intended decision. AP is a ranking summary; it is not a percentage of casualties classified correctly.

| Measure | Purpose | Required interpretation/reporting |
|---|---|---|
| Average precision, primary | Ranking of KSI cases under imbalance | State non-interpolated AP; report per-road prevalence and collision-cluster CI |
| Macro-F1 | Balanced summary of both class F1 scores | Evaluate at the training-selected threshold; do not call it operational utility |
| Balanced accuracy | Average sensitivity across classes | Report alongside positive-class recall |
| KSI precision, recall and F1 | Detection yield and missed KSI burden | Show TP, FP, TN and FN plus supports and threshold |
| ROC-AUC | Complementary discrimination | Retain as secondary; do not use it alone to argue minority-class usefulness |
| Brier score | Probability error, lower is better | Compare with the training-prior baseline on the same cases; inspect reliability plots |
| Paired AP difference | Feature-set or matched-training comparison | Same test casualties and collision resamples; define subtraction direction |
| Calibration intercept/slope | Optional probability diagnostics | Distinguish evaluation from fitting a calibrator; give uncertainty |
| Jensen-Shannon distance | Descriptive covariate-distribution difference | State distance rather than divergence, base 2 and bin/category definitions; avoid causal claims |
| SHAP rank correlation | Descriptive agreement of importance rankings | Explain fitted model, reference and sample dependence; log-odds scale |
| Runtime and resource use | Computational feasibility | Actual hardware, elapsed training/search time, software versions and thread count |
| Subgroup metrics | Coverage and uneven performance | Denominators and sparse-group limits; do not claim fairness from overall metrics |

Useful definitions for Methods are AP = sum over score thresholds of precision times recall increment; Brier = mean squared probability error; and balanced accuracy = (KSI sensitivity + slight sensitivity)/2. Specify the positive class and score direction wherever a metric appears.

Retain both equal-road summaries and pooled summaries, clearly labelled. Four road folds are not 40 independent geographic experiments merely because multiple models and feature sets were evaluated. Do not use a naive test treating these 40 rows as independent replications.

The no-skill constant-score AP equals prevalence within a single test set. The pooled LOMO dummy AP is approximately 0.1334 rather than overall prevalence 0.1447 because four models contribute four different training-prior scores. Explain this if pooled dummy metrics are shown.

## 7 Journal article structure

Retain the agreed title. A shorter title can be considered only if the eventual journal imposes a limit. Prepare an empirical original-research article. The following word budgets are editorial targets, not publication rules; a complete draft would be roughly 4,000-5,500 main-text words before references and supporting material.

| Section | Intended content | Suggested budget |
|---|---|---:|
| Title and authors | Exact target, motorway transfer, STATS19; genuine authorship details | Journal limit |
| Abstract | Problem, cohort, outcome, LOMO design, key numerical findings and limitations | 200-250 words until journal selected |
| Keywords | STATS19, casualty severity, KSI, geographic generalization, motorway, machine learning | 5-7 provisional |
| 1 Introduction | Practical validation problem; established work; precise gap; objectives/contributions | 650-850 |
| 2 Related work | Focused methodological comparison, especially transfer protocols and outcome units | 450-650 |
| 3 Materials and methods | Data release, eligibility, linkage, labels, predictor availability, models, tuning, splits, metrics and uncertainty | 1,300-1,650 |
| 4 Results | Cohort, per-road primary results, feature comparison, matched experiment, temporal check, probability behaviour and SHAP | 850-1,100 |
| 5 Discussion | Meaning of transfer results; comparison with literature; recording and predictor limitations; scope of use | 650-900 |
| 6 Conclusion | Direct answer to questions; numbers consistent with Results; restrained future work | 150-200 |
| Declarations | Data/code, funding, interests, roles, ethics and required AI disclosure | Journal policy |
| References | Verified sources, datasets and software; one consistent style | Journal policy |
| Supporting information | Feature contract, tuning grid, all results, split details and robustness analyses | As needed |

Methods should explicitly report three inner collision-grouped folds; three candidate configurations per learned family; AP-based configuration selection; macro-F1 threshold search from 0.02 to 0.98 using training OOF predictions; and no outer-label threshold selection. Inner folds are grouped, not geographically or chronologically blocked. Class balancing is a candidate choice, and no synthetic oversampling was performed.

The current abstract has approximately 271 whitespace-delimited words. It exceeds the university's 150-200-word report instruction, but whether it exceeds an article limit depends on the chosen journal. The existing DOCX contains approximately 7,399 words including tables, references and supplements; this is not a main-text-only word count.

## 8 Tables and figures

Use native editable tables and plot files exported from the numerical results. Model-result images should be graphs, not screenshots of notebook cells. Keep axis units, prevalence references, sample sizes, confidence-interval definitions and subtraction directions in captions.

| Main item | Content | Existing source |
|---|---|---|
| Table 1 | Focused comparison with relevant research | Update current literature table |
| Table 2 | Cohort and KSI prevalence by motorway | `dataset_summary.csv` |
| Table 3 | Per-road model scores, AP intervals and minority-class metrics | `lomo_results.csv` |
| Table 4 | Matched external/mixed comparison, deltas and composition | `matched_test_comparison.csv` |
| Figure 1 | Evaluation workflow and road holdout matrix | `03_workflow_and_splits` |
| Figure 2 | Primary road-specific AP with intervals and prevalence | `07_main_lomo_AP` |
| Figure 3 | Extended minus Core AP, preferably with paired intervals | Revise `08_feature_set_comparison` |
| Figure 4 | Probability reliability and/or matched deltas, depending on main emphasis | `11_calibration`, `12_matched_generalization_comparison` |
| Figure 5 if space permits | SHAP importance/rank comparison | `14_SHAP_stability` |

Place complete tuning settings, all numerical metrics, distributions, missingness, ROC plots, additional confusion matrices, temporal results and detailed SHAP panels in supporting information if main-text space is limited. The 19 available figures need not all appear in the article.

The code exports vector PDF and PNG plots with a 300-DPI save setting. Final compliance depends on each journal's allowed formats and the resolution at the final printed size. Review every resized panel for readable labels. The current draft contains five embedded images and several landscape sections; this is an observation from OOXML structure, not a completed visual page-layout review.

## 9 Formatting and the university report

### Article preparation until a journal is selected

Use an editable single-column working manuscript with legible 11-12-point text, numbered headings, page numbers, consistent terminology and editable equations/tables. Font, spacing, reference style, columns, margins, anonymous-review files and artwork format must then follow the chosen journal's current author instructions. These are provisional working settings.

The supplied `Research paper format.pdf` is a four-page published IEEE-style sentiment-analysis paper, not an ISSN author manual. Its two-column appearance and Roman-numbered sections may illustrate a conference layout, but its copyright block, pagination and text must not be copied into this article.

As a verified example of journal variation, PLOS One currently requires a single-column, double-spaced manuscript, page and continuous line numbering, a maximum 300-word abstract and Vancouver references. It also specifies separate figure files [W3]. That example shows why a two-column sample cannot be treated as a universal requirement. It is not a selection of PLOS One for this project or a claim of acceptance eligibility.

### University report requirements verified from the supplied sample

Maintain this as a separate deliverable. The earlier instruction to follow the JU sample remains applicable to the university report; it does not establish a journal's format.

| Report element | Verified requirement in the JU sample |
|---|---|
| Paper | A4 |
| Margins | Top/bottom/right 1 inch; left 1.5 inches |
| Body | Times New Roman, 12 pt, justified, 1.5 line spacing |
| Chapter title | Times New Roman, bold, 18 pt |
| Heading levels | 16 pt, 14 pt and 12 pt, bold; 12-pt space before as specified |
| Abstract | 150-200 words in one italic paragraph; TNR 12 pt; keywords separately |
| Abstract heading | TNR 16 pt, bold italic; stated blank-line spacing |
| Figure and table captions | Garamond bold 10 pt, centred; figures below and tables above |
| Pagination | Centred Roman numerals before Introduction; Arabic from Introduction through bibliography |
| Front matter | Title page, declaration, certificate, acknowledgement, abstract, contents and lists |
| Chapters | Introduction; Literature Review/Analysis including feasibility; System Design; Implementation; Testing and Results; Conclusion/Future Work |
| References | Harvard or IEEE style, consistently applied |
| Submission | Guide checks soft copy before printing; binding/copies as instructed |

The sample contains placeholders and unrelated example figure/table titles; these should be replaced with accurate project content. Put the actual data relationships and workflow in System Design. Do not invent a database, deployed software, UML functions or clinical users merely to fill a template.

## 10 Feasibility and readiness

| Dimension | Assessment from current evidence | Remaining condition |
|---|---|---|
| Technical | Feasible: complete saved experiments, 40 fitted outer models, reconciled raw cohort and predictions | Fresh environment reproduction and focused sensitivity work |
| Data | Sufficient for this bounded binary study; 1,618 KSI cases | Recording heterogeneity, release provenance and domain representativeness |
| Computational | Existing compact search completed; saved predictions permit inexpensive metric/CI work relative to retraining | Measure actual hardware/runtime; refits for new protocols cost more |
| Economic | Public data and open-source analysis reduce direct research costs | Journal charges, waivers and institutional support unknown; no fee estimate is justified yet |
| Operational | Feasible as retrospective analysis of reported casualties | No evidence for prospective alerts, dispatch or intervention benefit |
| Scientific contribution | A focused evaluation study is defensible | Current literature comparison and careful non-causal claims |
| Submission readiness | Revision required | Complete Priority A and the selected journal's requirements |

No numerical acceptance probability or readiness percentage is assigned. Those would imply a precision the evidence does not support. A highly selective methods journal may require a broader methodological contribution; a journal accepting rigorous empirical evaluation may fit better. Topic fit alone is insufficient to predict editorial interest.

## 11 Publication integrity and journal selection

Before paying or submitting, verify the exact journal title, publisher and ISSN together; compare the record with the authentic journal website. Check the scope, peer-review process, recent relevant articles, editorial contacts, archiving, publication fees and author rights [W4]. If the college requires a particular index, confirm the journal directly in that index's current source list. ISSN registration alone does not establish Scopus, Web of Science or DOAJ coverage.

Prepare a short journal compliance sheet with these fields: journal name and URL; print/electronic ISSN; article type; scope evidence; review anonymity; template; abstract/main-text limits; reference style; artwork rules; data/code policy; ethics and AI policy; declarations; fee/waiver terms; verified indexing if required; date checked. Unknown fields remain explicitly pending.

No universal acceptable similarity percentage or AI-writing score applies. Review textual overlap for proper attribution, quotations, reused methods and references; never use paraphrasing solely to conceal copied work. Explain the actual use of AI in research, code and drafting as required. For example, PLOS requires disclosure of substantive content/code assistance and human validation, with a stated exception for language-only improvements [W9]. The relevant policy is that of the selected journal.

The authors must be able to explain the joins, binary target, collision grouping, AP, threshold selection, matched comparison and the limitations. Do not invent funding, author contributions, data access dates, repository DOIs, significance tests or approval decisions. Prepare a cover letter describing the bounded empirical contribution and disclose related dissemination under the journal's policy. Submit to one journal at a time unless that venue explicitly permits another arrangement.

## 12 Ordered completion plan and submission gate

| Stage | Concrete output | Completion criterion |
|---|---|---|
| 1 Scientific freeze | Dated protocol and run manifest | Original benchmark preserved; exploratory additions identified |
| 2 Evidence strengthening | Stable CIs, paired feature-set differences and reporting-system sensitivity | Results and limitations updated in both tables and prose |
| 3 Literature positioning | Verified comparison matrix with current transfer papers | Each contribution distinguished from the closest work |
| 4 Article revision | Revised manuscript and supplement | Every quantitative claim traced to an output; no unsupported superiority or deployment claims |
| 5 Journal compliance | Completed venue-specific checklist | Authentic journal selected and current author rules checked |
| 6 Reproducibility package | Code, environment, hashes, settings, splits and results with documentation | Another researcher can follow the analysis; availability statement is truthful |
| 7 Final author review | Approved authorship/declarations, formatted files and cover letter | All authors approve; required files and checks complete |

Minimum submission gate:

- [ ] Target journal, authentic website and matching ISSN verified.
- [ ] College acceptance conditions, including any indexing requirement, confirmed.
- [ ] Claims remain casualty-level and retrospective.
- [ ] Current related work reviewed and novelty appropriately bounded.
- [ ] CI stability addressed and inferential comparisons use paired uncertainty where claimed.
- [ ] Severity-recording differences analysed or explicitly justified as a remaining limitation.
- [ ] Class imbalance, false negatives, probability failures and all planned model results retained.
- [ ] Data release, code version, package environment and reproduction instructions recorded.
- [ ] Stale README handoff and old-machine `LATEST_RUN.txt` path corrected in the final reproducibility package.
- [ ] Real author, ethics, funding, interests, contribution and AI-use declarations completed as applicable.
- [ ] Every reference and figure/table citation verified.
- [ ] Final manuscript rendered and checked visually in the required template.
- [ ] All authors approve the complete submission package.

The publication plan and saved-output audit are complete. Training reruns, new experiments, manuscript revision, public repository creation, payment and journal submission are subsequent tasks; they have not been performed as part of this planning request.

## Sources

### Supplied project and university material

- Project files: `Motorway_Severity_Study_Source.py`, `Motorway_Severity_Study.ipynb`, `Motorway_Severity_Research_Paper_Draft.docx`, README, requirements lock and the completed run identified above.
- DfT supplied documents: `dft-road-casualty-statistics-severity-adjustment-figure-guidance.docx`; `Understanding-historical-road-safety-data.docx`; and the 2025 XLSX codebook.
- [U1] [JU Sample Major Project Report](https://chatgpt.com/library?file_id=libfile_bd455c4ff1c48191b045bc09c55703b3&account_id=personal), especially the final formatting pages.
- [U2] [Project guide lines](https://chatgpt.com/library?file_id=libfile_f0cecc8853408191aae5e8cb712b4964&account_id=personal).
- [U3] [Research paper format](https://chatgpt.com/library?file_id=libfile_64330df11fb08191981dc5e4a636efed&account_id=personal), a sample published paper.

### External primary and official sources checked for this plan

- [W1] ISSN International Centre. [What is an ISSN](https://www.issn.org/understanding-the-issn/what-is-an-issn/).
- [W2] UK Department for Transport. [Road safety open data](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data). Check data coverage, severity-recording guidance and revision notices.
- [W3] PLOS One. [Submission guidelines](https://journals.plos.org/plosone/s/submission-guidelines). A journal-specific example, not the project's selected venue.
- [W4] Think Check Submit. [Journal checklist](https://thinkchecksubmit.org/journals/).
- [W5] Gan J, Li L, Zhang D, Yi Z, Xiang Q. [An Alternative Method for Traffic Accident Severity Prediction Using Deep Forests Algorithm](https://onlinelibrary.wiley.com/doi/full/10.1155/2020/1257627). Journal of Advanced Transportation, 2020, article 1257627.
- [W6] Le KG. [Safety-oriented and explainable machine learning for KSI crash risk prediction Evidence from the United Kingdom](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0347873). PLOS One, 2026, 21(4), e0347873.
- [W7] Zhou B, Zhu H, Ma Z, Li Z, Li D. [Few-shot cross-city traffic injury severity prediction a context-aware domain generalization meta-learning approach](https://doi.org/10.1016/j.aap.2026.108692). Accident Analysis and Prevention, 2026, 236, 108692. [Author-institution record](https://eprints.ncl.ac.uk/313166). Full-text methodological comparison remains to be completed.
- [W8] [Calibrated and Explainable Gradient Boosting for Road Traffic Crash Severity Prediction SHAP Audit and Cross-Jurisdiction Transfer Evaluation](https://www.mdpi.com/2076-3417/16/12/5876). Applied Sciences, 2026, 16(12), 5876.
- [W9] PLOS. [Ethical publishing practice](https://journals.plos.org/plosone/s/ethical-publishing-practice), especially AI tools and disclosures.

Web policies and indexing can change; recheck the chosen journal's rules at submission. Literature comparisons above are limited to the evidence-access level stated in Section 3.
