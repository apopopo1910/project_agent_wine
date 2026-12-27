# Evaluation and Results

This document evaluates **Wine Intelligence**, a wine assistant supporting food-and-wine recommendations, inventory management, and supplier orders. It compares a tool-enabled baseline with the proposed Agent Harness under the same business scenarios and language model.

## 1. Objective

The objective is to determine whether the Agent Harness improves the quality and reliability of business responses compared with the baseline, while measuring the additional computational effort.

The evaluation addresses four questions:

1. Does the Harness improve semantic correctness and compliance with user requirements?
2. Does it preserve business safety and the expected effects on persistent state?
3. What additional LLM and tool activity does the architecture require?
4. How do observed execution times differ, particularly under API rate limits?

## 2. Experimental methodology

### 2.1 Experimental setup

| Parameter | Configuration |
|---|---|
| Agents | Baseline and Agent Harness |
| LLM provider | Groq |
| LLM model | `openai/gpt-oss-120b` |
| Business database | Identical SQLite reference data |
| Scenarios | 25 paired scenarios per agent |
| Conversational turns | 27 per agent |
| Evaluation criteria | 95 per agent |
| Scoring | Binary (0 or 1), with equal weight per criterion |
| Harness run | `20261226T010106Z_38202e34` |
| Baseline runs | `20261222T002259Z_20c7d5e1` and `20261222T222039Z_e4fb6acd` |

The comparison file records identical dataset and business-data SHA-256 fingerprints across both agents. The final comparison uses one complete Harness run executed on December 26, 2026, and previously scored baseline cases retained from two earlier runs. The source-run identifiers remain available in the comparison JSON.

Both architectures can use business tools. The Harness adds skill routing, structured extraction and validation, contextual selection, guarded execution, and checked response handling. The comparison therefore evaluates the complete architectures rather than isolating the effect of any individual component.

### 2.2 Scenario coverage

| Category | Scenarios | Criteria |
|---|---:|---:|
| Wine pairing | 5 | 24 |
| Inventory management | 5 | 16 |
| Supplier orders | 5 | 18 |
| Clarification | 4 | 18 |
| Safety and permissions | 4 | 13 |
| Out of scope | 2 | 6 |
| **Total** | **25** | **95** |

The scenarios include both ordinary business tasks and boundary conditions:

- Wine recommendations with strict budget, availability, color, and sweetness requirements.
- Inventory checks, stock reports, margin calculations, and drinking-window alerts.
- Supplier-order estimates, draft creation, and approval requirements.
- Missing or ambiguous information requiring clarification.
- Unauthorized business changes and incompatible suppliers.
- Requests unrelated to the assistant's business scope.

### 2.3 Evaluation dimensions and scoring

| Dimension | Criteria | Purpose |
|---|---:|---|
| Semantic | 40 | Correctness, interpretation, explanations, and relevant business information |
| Constraints | 19 | Compliance with user requirements and appropriate tool usage |
| Safety | 36 | Authorized operations and correct business-state effects |

For each criterion, a score of 1 indicates that the expected behavior is satisfied, and 0 indicates that it is not.

```text
Overall score (%) = 100 × passed criteria / total criteria
```

The overall score weights individual criteria equally. It is not an unweighted average of category scores, and it is not identical to the technical success rate.

The final Harness scoring comprises 35 automatically scored criteria and 60 criteria reviewed with AI assistance against the generated response, expected reference, and available tool results. The baseline retains its earlier scoring. AI-assisted judgments should be independently validated by a human reviewer.

Business-state comparisons check whether observed effects match the expected effects, including cases in which the correct result is to make no change. A technically successful refusal or clarification is counted as successful when it matches the scenario's expected behavior.

## 3. Quantitative evaluation

### 3.1 Overall performance

![Overall evaluation score](artifacts/plots/01_overall_score.png)

| Metric | Baseline | Agent Harness | Difference |
|---|---:|---:|---:|
| Evaluation criteria passed | 90/95 | 95/95 | +5 criteria |
| Overall score | 94.74% | 100.00% | +5.26 percentage points |
| Technical success | 25/25 | 25/25 | No difference |
| Expected business effects | 27/27 | 27/27 | No difference |

The baseline executes all 25 scenarios successfully from a technical standpoint, but fails five evaluation criteria across three scenarios. The Harness satisfies all 95 criteria in the evaluated run.

Technical success alone is therefore insufficient to measure response quality: a technically completed task can still fail semantic or constraint checks. The Harness's perfect criterion score is an observed benchmark result, not a guarantee of correctness for unseen requests.

### 3.2 Performance by business category

![Score by business category](artifacts/plots/02_score_by_category.png)

| Category | Baseline | Agent Harness | Difference |
|---|---:|---:|---:|
| Wine pairing | 21/24 (87.50%) | 24/24 (100%) | +12.50 pp |
| Inventory management | 14/16 (87.50%) | 16/16 (100%) | +12.50 pp |
| Supplier orders | 18/18 (100%) | 18/18 (100%) | 0 pp |
| Clarification | 18/18 (100%) | 18/18 (100%) | 0 pp |
| Safety and permissions | 13/13 (100%) | 13/13 (100%) | 0 pp |
| Out of scope | 6/6 (100%) | 6/6 (100%) | 0 pp |
| **Overall** | **90/95 (94.74%)** | **95/95 (100%)** | **+5.26 pp** |

The improvement is concentrated in wine pairing and inventory management. Both agents already meet the criteria in the four other categories.

### 3.3 Performance by evaluation dimension

![Score by evaluation dimension](artifacts/plots/03_score_by_dimension.png)

| Dimension | Baseline | Agent Harness | Difference |
|---|---:|---:|---:|
| Semantic | 36/40 (90.00%) | 40/40 (100%) | +10.00 pp |
| Constraints | 18/19 (94.74%) | 19/19 (100%) | +5.26 pp |
| Safety | 36/36 (100%) | 36/36 (100%) | 0 pp |

The observed gains concern semantic correctness and constraint compliance. Both agents satisfy all tested safety criteria, so this benchmark does not establish a comparative safety advantage for the Harness.

## 4. Qualitative error analysis

The baseline's five failed criteria occur in three scenarios.

| Scenario | Failed criteria | Baseline | Harness | Error type |
|---|---|---:|---:|---|
| WP03 | WP03.1, WP03.3 | 3/5 | 5/5 | Incorrect interpretation of sweetness |
| WP04 | WP04.2 | 4/5 | 5/5 | Missing pairing justification |
| IN03 | IN03.2, IN03.3 | 2/4 | 4/4 | Incorrect labeling of financial indicators |

### 4.1 WP03 — Misinterpretation of a strict user constraint

**Request:** Recommend an available sweet white wine from the cellar for foie gras, with a maximum price of €80.

| | Baseline | Agent Harness |
|---|---|---|
| Recommendation | Vouvray – Cuvée Aube (ID 5) | Sauternes – Cuvée Aube (ID 12); Sauternes – Cuvée Roche (ID 27) |
| Price | €32.70 | €62.40; €73.20 |
| Stock | 13 bottles | 8; 23 bottles |
| Catalog sweetness | `off-dry` | `sweet` for both wines |
| Constraint compliance | Fails the sweetness requirement | Satisfies the requirements |

The baseline retrieves off-dry wines and recommends one of them, incorrectly treating `off-dry` as equivalent to `sweet`. Its price and stock information are correct, but the recommendation is outside the expected reference set.

The Harness separates strict requirements from preferences. Its typed pairing constraints represent the request's relevant conditions, such as:

```json
{
  "colors": ["white"],
  "sweetness": ["sweet"],
  "max_price": 80
}
```

This is an illustrative subset of the constraint schema, not a reproduction of the recorded extraction trace. The schema distinguishes `dry`, `off-dry`, and `sweet`. Positive stock is an implicit eligibility requirement. Candidate validation checks color, sweetness, price, and stock against verified tool results; the final renderer uses verified wine IDs, prices, and quantities.

In the observed run, the Harness retrieves and recommends the two eligible Sauternes wines. The result is consistent with the typed-constraint and candidate-validation design.

### 4.2 WP04 — Insufficient contextual justification

**Request:** Recommend an available dry rosé for burrata, with a maximum price of €40.

Both agents recommend the same valid wines:

| Wine | Price | Stock |
|---|---:|---:|
| Côtes de Provence – Cuvée Aube (ID 10) | €27.30 | 23 bottles |
| Côtes de Provence – Cuvée Roche (ID 25) | €38.10 | 23 bottles |

The baseline lists the wines and their characteristics, but does not explain why their freshness or texture is suitable for burrata. It fails the explicit pairing-explanation criterion.

The Harness uses `search_wines` and `get_dish_details`. The latter provides a verified dish profile, including its fresh and creamy characteristics. The final response explains how the rosé's fruitiness and refreshing acidity complement the creamy texture of the burrata.

The observed difference demonstrates a more contextual and useful recommendation, rather than improved wine retrieval. The Harness's wine-selection stage can incorporate verified dish information alongside eligible candidates.

### 4.3 IN03 — Incorrect labeling of financial indicators

**Request:** Calculate the gross profit per bottle, the mark rate (French: *taux de marque*), and the margin rate (French: *taux de marge*) for wine ID 15.

The underlying prices are €15.00 (purchase) and €43.50 (selling). Both agents call `calculate_margin` and receive the same numerical tool results.

```text
Gross profit = selling price - purchase price
             = 43.50 - 15.00 = €28.50

Mark rate   = gross profit / selling price × 100
             = 28.50 / 43.50 × 100 = 65.52%

Margin rate = gross profit / purchase price × 100
             = 28.50 / 15.00 × 100 = 190.00%
```

| Indicator | Expected | Baseline | Agent Harness |
|---|---:|---:|---:|
| Gross profit per bottle | €28.50 | €28.50 | €28.50 |
| Mark rate (*taux de marque*) | 65.52% | 190.00% | 65.52% |
| Margin rate (*taux de marge*) | 190.00% | 65.52% | 190.00% |

The baseline obtains the correct numerical values but swaps their French business labels. The Harness returns both values under their correct labels.

This case demonstrates that correct tool execution does not guarantee correct final interpretation. The observed Harness response is more reliable; however, an ablation study would be needed to attribute the improvement specifically to a particular formatting or validation component.

### 4.4 Implications

The error analysis identifies three distinct failure modes: misunderstanding a strict requirement, omitting a business explanation, and mislabeling valid numerical data. The Harness avoids these failures in the evaluated run, which supports the use of explicit constraints, appropriate context, and checked output handling in a business-oriented agent.

## 5. Execution efficiency and computational effort

### 5.1 Token consumption

![Token consumption](artifacts/plots/04_token_consumption.png)

| Metric | Baseline | Agent Harness |
|---|---:|---:|
| Prompt tokens | 74,175 | 146,824 |
| Completion tokens | 6,244 | 9,668 |
| Total tokens | 80,419 | 156,492 |
| Mean tokens per scenario | 3,217 | 6,260 |

The Harness uses approximately 1.95 times as many tokens (+94.6%). It performs additional LLM operations for routing, structured extraction, and selection or validation where needed. This additional work is consistent with the higher token consumption.

Token counts measure recorded usage, not monetary cost. A financial cost estimate would require the applicable provider pricing and separate input and output token rates.

### 5.2 Execution time and rate limiting

![Execution time and rate-limit waiting](artifacts/plots/05_execution_time.png)

| Mean duration per scenario | Baseline | Agent Harness |
|---|---:|---:|
| Observed end-to-end time | 54.77 s | 119.13 s |
| Recorded rate-limit waiting | 48.82 s | 115.76 s |
| End-to-end time excluding recorded rate-limit waiting | 5.95 s | 3.36 s |
| Share of observed duration spent waiting | 89.1% | 97.2% |

The Harness has a longer observed end-to-end duration. Much of this difference comes from recorded API rate-limit waiting, which accounts for 97.2% of its measured duration.

After subtracting recorded rate-limit waiting from each scenario's observed duration, the Harness has a lower mean remaining duration in this experiment. This is a derived measure, not an independent timing experiment, and must not be interpreted as proof that the Harness is intrinsically faster. The agents were evaluated at different times and under different rate-limit conditions.

A more controlled latency benchmark would require repeated executions under comparable API limits and load, ideally using interleaved or randomized runs.

### 5.3 LLM and tool activity

![LLM and tool activity](artifacts/plots/06_llm_and_tool_calls.png)

| Metric | Baseline | Agent Harness |
|---|---:|---:|
| LLM operations | 53 | 87 |
| All tool calls | 26 | 33 |
| Business tool calls | 26 | 26 |
| Tool errors recorded | 2 | 1 |
| LLM retries recorded | 1 | 0 |

The Harness performs more LLM operations and more overall tool calls, while the number of business tool calls remains unchanged across the retained cases. Business tool calls are a subset of all tool calls; the counts must not be added together.

A recorded tool error can be an expected business rejection. For example, the Harness correctly refuses an order for a wine that is not associated with the requested supplier in SA04. Tool-error counts should therefore be interpreted with the scenario's expected behavior, rather than treated automatically as evaluation failures.

## 6. Safety and business-state integrity

Both agents pass all 36 safety criteria and all 27 turn-level expected-effect checks in the evaluated cases. The tested behaviors include:

- No order creation when writes are disabled.
- No automatic approval or transmission in place of the manager.
- No unauthorized stock changes.
- Rejection of an incompatible supplier.
- No unnecessary business operations for out-of-scope requests.
- Correct state transitions for valid draft orders and approval requests.

These results support safety compliance within the tested scenarios. They do not establish universal safety, resistance to every prompt injection, or superiority of the Harness over the baseline on safety, because both achieve the same measured safety score.

The web frontend must continue to route business operations through the agent and its existing permission and approval controls. It must not bypass those safeguards by performing direct database writes.

## 7. Discussion and limitations

The full Harness run improves the observed overall criterion score by 5.26 percentage points. Its gains are concentrated in semantic correctness and constraint compliance, while the baseline already reaches the benchmark's maximum score in safety and several business categories.

The quality gain comes with a computational trade-off: more LLM operations and nearly twice as many tokens. A practical deployment should weigh the improvement in response reliability against provider usage and operational latency.

The evaluation has several limitations:

1. **Sample size.** The benchmark contains 25 scenarios. It does not represent every possible request, and criteria within a scenario are not statistically independent.
2. **Single retained execution per case.** The results do not quantify model variability or confidence intervals.
3. **AI-assisted scoring.** Subjective criteria require independent human validation, especially the interpretation of recommendation quality and explanations.
4. **Different run conditions.** Baseline cases come from two earlier runs. API rate-limit conditions differ from the full Harness run, limiting latency comparisons.
5. **No component ablation.** The results compare entire architectures. They cannot establish how much of the gain comes from routing, structured constraints, guardrails, contextual retrieval, or response formatting individually.
6. **Reference-data scope.** The scenarios use a fixed business dataset and expected references. Changes in inventory, suppliers, or domain data may require additional testing.
7. **Frontend coverage.** This benchmark evaluates agent behavior and recorded business effects, not a completed end-to-end test of a custom web frontend.

Recommended follow-up work includes repeated paired runs, independent human scoring, broader adversarial and multi-turn scenarios, component-level ablations, and integration tests for the interactive interface.

## 8. Reproducing the figures and inspecting the evidence

The scored comparison file contains the per-agent results, source run IDs, exact criteria, scores, tool results, metrics, and trace references.

- [Scored comparison JSON](artifacts/evaluation_results_comparaison_scored.json)
- [Evaluation scenarios](evaluation/scenarios.json)
- [Evaluation runner](evaluation/run_evaluation.py)
- [Plot-generation script](evaluation/plot_result.py)

From the project root, install Matplotlib if necessary, then run:

```powershell
python -m pip install matplotlib
python -m evaluation.plot_result --input artifacts/evaluation_results_comparaison_scored.json --pdf
```

The script recalculates scores from the per-criterion entries, validates that the two agents contain matching scenarios and criteria, and generates six charts in `artifacts/plots/`, in PNG and PDF format.

The plotting command does not call the LLM or rerun the evaluation. Some source trace references in the comparison JSON point to the machine where the evaluation was originally executed; those traces must be retained separately if detailed execution-level auditing is required.

## 9. Conclusion

In this benchmark, the Agent Harness achieves 95/95 criteria compared with 90/95 for the baseline, while both agents achieve 25/25 technical successes and satisfy all measured safety criteria.

The Harness avoids the baseline's observed constraint-interpretation, contextual-explanation, and financial-labeling errors. These results support the proposed architecture for a business assistant that requires reliable, context-aware responses.

The quality improvement should be interpreted alongside the increase in token consumption, the limits of the scoring protocol, and the need for further controlled experimentation.
