# Semantic Annotation Prompt Comparison — Experiment Plan

## Objective

Compare the current prompt with the proposed enhanced prompt on the same adjudicated sample of about 120 fields from the current 126 formal datasets. Measure semantic correctness and whether added dataset/schema context reduces unsupported high-confidence labels.

This is a plan only. No LLM request, label edit, model training, taxonomy change or data reprocessing is included.

## Experimental arms

| Arm | Prompt and payload |
|---|---|
| Baseline | Current classify_batch prompt in machine_learning/semantic_annotation/v2/annotate_fields.py: taxonomy names; dataset ID, name, publisher and source format; field name, inferred type and up to three sample values. |
| Enhanced | annotation_prompt_v2.md: same taxonomy codes/names plus dataset description, keywords, complete schema context, field counts/missingness and existing example values. |

Freeze prompt text and input snapshot before the experiment. Keep taxonomy v2.0, all 17 L1 and all 97 L2 codes identical.

## Sample design: target 120 unique fields

Use only field records belonging to the current 126 formal dataset IDs. Do not draw from the previously excluded 40 datasets. Select from the enhanced preview and current v2 annotation status table.

| Stratum | Target | Selection intent |
|---|---:|---|
| Current REVIEW | 40 | Include available REVIEW cases among low-support categories and boundary cases where feasible; fill remaining slots from other REVIEW fields. Current REVIEW rows exist in L03/L04/L05/L06/L12/L16, but none are currently labeled L07 or L14. |
| Current UNLABELED | 20 | Include blank-code and code-present UNLABELED fields; prioritize fields with observed values and cases where dataset/schema context may help. |
| Boundary cases | 30 | L02/L03/L05 contrasts (10); L04/L08 contrasts (8); L16/L17 contrasts (8); four additional documented ambiguity cases. Include currently SUGGESTED fields where needed to test a real boundary. |
| Same-name / same-normalized-name across datasets | 14 | Select seven pairs with differing current codes across datasets. Reviewers must determine whether the meanings actually differ. |
| Ordinary controls | 16 | Sample ordinary SUGGESTED fields across represented L1 classes and data types. |
| **Total** | **120** | Deduplicate by (dataset_id, field_name) in the order above. |

If a stratum has fewer eligible fields than its target, use all eligible fields and top up from the remaining REVIEW/UNLABELED pool, documenting the shortfall. Do not fill L07/L14 quotas with unsupported fields. Their zero coverage is a limitation to report, not a reason to guess.

### Deterministic selection procedure

1. Restrict candidates to the 126 IDs in selected_dataset_manifest.csv.
2. Join each candidate to the enhanced preview on (dataset_id, field_name).
3. Use current review_status and annotation_method only for stratification, not as gold labels.
4. Exclude exact-rule matches from the prompt comparison because production rules bypass the LLM. Do not change rules.json. Record their count separately.
5. Within each stratum, sort by SHA-256 of dataset_id + "|" + field_name and take the required number.
6. Deduplicate across strata. For homonyms, select pairs from different datasets with the same normalized name and different current L1 codes. For controls, rotate through represented L1 codes.
7. Freeze a sample manifest containing dataset ID, field name, stratum, current status/method and input snapshot hash.

The prepared sample is experiment_sample_manifest.csv. It contains 120 unique fields from 60 datasets. Thirteen fields have no example values. The strata contain 40 REVIEW, 20 UNLABELED, 30 BOUNDARY, 14 HOMONYM and 16 CONTROL fields. Strata are assigned once in that order. The current statuses across the whole sample are 62 REVIEW, 21 UNLABELED and 37 SUGGESTED. These are selection metadata only.

Boundary candidates were selected using current codes and homonym pairs using normalized names and differing codes. These heuristics identify cases for review. Human adjudication must establish the actual meanings. The sample contains 13 fields with empty preview examples, including 11 in the UNLABELED stratum.

## Paired-run controls

- **Same fields:** Both arms receive the exact same 120 (dataset_id, field_name) cases.
- **Same order and batches:** Preserve ordered fields and batch membership in both arms. Enhanced requests may add context but must not add or remove target fields.
- **Same model:** Use the same provider, model identifier and available model snapshot in both arms. Record provider/model metadata because a mutable alias may change.
- **Same generation settings:** Keep temperature, token budget, retry policy and timeout identical. Use temperature 0 if supported.
- **Same taxonomy:** Supply the same serialized L1/L2 codes and names to both arms.
- **Rule handling:** Exclude rule-matched fields from the primary comparison so each selected field is classified by both prompts. The exact-rule result can be reported separately as an unchanged pipeline reference, never as gold truth.
- **Baseline output normalization:** Keep baseline prompt semantics unchanged. A deterministic parser may map its existing node_id, l1_code, l2_code, confidence and explanation to a common evaluation record. It must not send enhanced context or instructions to baseline.
- **No result reuse:** Do not load prior candidate outputs as model answers. Run both arms from frozen prompt/input snapshots so cached labels cannot favor one arm.

## Execution steps for a later authorized run

1. Review the sample manifest and freeze hashes of it, the preview, current candidates, taxonomy, rules and both prompt texts.
2. Prepare a blinded reference sheet. Have reviewers label fields independently and resolve disagreements or mark insufficient evidence.
3. Build paired requests with identical target keys, order and batch membership. Use the original baseline prompt and enhanced prompt respectively. Bypass prior-result reuse for both arms in the experiment only.
4. Save raw responses and normalized predictions in a separate experiment output directory. Validate node IDs, field names, code pairs and JSON parsing. Record failures and retries.
5. Compare both arms against the same adjudicated reference. Report class changes, correctness and abstentions. Review disagreements before considering production use.

The current code uses deepseek-chat, temperature 0, max_tokens 3000, a 60-second timeout and up to two retries. Use those settings in both arms if supported. The baseline uses the existing candidate row's sample_values and the original classify_batch payload. The enhanced arm uses preview example_values and context. Keep current status and label columns out of both prompts. Group by dataset and use at most 12 target fields per request. With the prepared sample, one request per dataset per arm gives 120 requests before retries. Check response length and parse failures before expanding the experiment.

This plan does not authorize or execute these steps.

## Reference labels and evaluation

Current SUGGESTED, REVIEW, UNLABELED and rule outputs are not ground truth. Before comparing predictions, have two human reviewers independently assign the best-supported existing L1/L2 code using available evidence; adjudicate disagreements and retain an “insufficient evidence” outcome. Reviewers should not see which prompt produced a prediction.

Report both L1 and L2:

- Accuracy and macro-F1 on adjudicated, classifiable fields.
- L1/L2 change rate and a baseline-to-enhanced transition table. Count improvements, regressions and changes where both predictions are wrong against the same reference.
- Human review accuracy as the proportion of predictions matching adjudicated labels. Report reviewer agreement before adjudication separately.
- Per-class precision/recall/F1 and confusion matrices, especially L02/L03/L05, L04/L08 and L16/L17.
- Coverage: proportion receiving a non-null prediction.
- Selective accuracy: accuracy among non-abstained predictions.
- Unsupported high-confidence rate: high-confidence predictions rejected by adjudication or based on evidence absent from input.
- Review burden: proportion flagged needs_review or adjudicated as insufficient evidence.
- Same-name consistency: whether identical names in different contexts are correctly distinguished. Do not reward identical labels when meanings differ.

The sample is intentionally enriched for rare and difficult cases. Its class frequencies are not natural prevalence estimates. Report stratum-specific metrics and the pooled sample metrics with their denominators. If population-weighted estimates are wanted, first record eligible population sizes and selection probabilities for each stratum.

For accuracy and macro-F1 on classifiable reference fields, count an abstention as a missed prediction for the reference class. Report selective accuracy and coverage separately. Score insufficient-evidence reference fields separately for appropriate abstention. Report parse failures as failures and include them in coverage denominators.

## Decision criteria to pre-register

Set numeric acceptance thresholds before running. At minimum require:

1. Enhanced does not reduce L1 macro-F1 on adjudicated cases.
2. Enhanced improves L2 accuracy or boundary-case accuracy, especially on the predeclared boundary strata.
3. Unsupported high-confidence rate does not increase.
4. Any coverage increase does not come from converting insufficient-evidence fields into unjustified labels.
5. Report uncertainty and counts; with about 120 fields, treat small metric differences as inconclusive.

Do not use the experiment to modify taxonomy or labels automatically. Production adoption requires separate review and human approval.

## Artifacts to record when later run

Expected outputs include the frozen sample, adjudicated reference sheet, paired predictions, a change and error report, and a concise metric summary. Group errors by boundary confusion, unsupported inference, incorrect L2, missed evidence, abstention and parse failure.

- Frozen sample manifest and input JSON SHA-256.
- Both exact prompt texts and taxonomy snapshot hash.
- Provider, model ID/snapshot, request settings, date and parsed/raw responses.
- Per-field baseline/enhanced outputs and parse/validation errors.
- Blinded adjudication sheet, disagreements and final reference outcomes.
- Evaluation code/version and metric report.
- Counts of fields excluded because exact rules bypass the LLM.
