# Agentic Home Loan Workbench: Design and Evaluation

**Jiajia Li (Selma)** · [Project overview and interface](../README.md)

**Selected failure cases** · [Repayment consistency](#31-preserving-assessed-figures-through-state-injection) · [Rate revisions](#32-replanning-based-on-reviewer-feedback) · [Context limits](#51-preventing-context-window-failures)

## 1. Application and design objectives

Preparing a home loan assessment requires a Relationship Manager (RM) to reconcile borrower and property records, check supporting documents, interpret product terms and prepare a letter for review. A revision can affect several of these steps. A proposed interest rate change, for example, alters the repayment calculation and may affect the assessment. A request to clarify the wording of the letter should leave the assessed terms intact.

The Agentic Home Loan Workbench brings these tasks into a single case workspace. Its principal design objective is to preserve consistency between the evidence available to the RM, the calculations performed for the case and the terms presented for approval, including after a revision.

## 2. System architecture and workflow

### 2.1 Case workspace and agent coordination

The [web application](../README.md#run-the-web-app) provides two interfaces backed by a FastAPI service. The customer explorer supports borrowing scenarios and product questions through a restricted set of tools. The RM workspace combines case records, assessment progress, a document checklist and a draft letter. An audit panel records agent activity and tool calls for inspection.

A LangGraph orchestrator routes each request to the relevant specialists. Eight agents share a pool of thirteen tools, with a separate set of permitted operations for each agent. The scope of a request determines how far the workflow proceeds. A document enquiry can conclude after validation, while a full in-principle approval (IPA) request follows the sequence below.

| Stage | Operation | Output |
|---|---|---|
| Borrower and property assessment | Retrieve case records and calculate loan terms | Borrower profile, eligible loan and repayment figures |
| Document and compliance checks | Check document completeness and evaluate applicable lending rules | Validation results for the case |
| Letter preparation | Populate the indicative terms table and compose the accompanying text | Draft IPA letter |
| Human review | Approve the draft or specify a revision | Approved letter or feedback for replanning |

### 2.2 State management and revision

The [workflow graph](../mas/graph.py) maintains structured case state across stages. Each specialist can use earlier results without reconstructing the assessment from the conversation. When the RM requests a revision, a replanning component selects the stage at which processing should resume. A revised assessment passes through validation and drafting before returning to the reviewer.

The same separation between case state and conversation history serves two purposes. It preserves calculated terms when a letter is revised and allows agents to discard earlier messages without losing the assessment. The following cases examine how these properties were established during development with synthetic borrower records.

## 3. Deterministic calculation and human oversight

### 3.1 Preserving assessed figures through state injection

The workbench uses the same calculated figures for the assessment and the indicative terms table. State injection removes the need for the drafting agent to transcribe financial values between the two stages.

In one test assessment, the loan calculator returned a monthly repayment of **S$4,490**. The draft letter displayed **S$2,299**. The discrepancy arose after the calculation, when the drafting agent supplied the repayment as an argument to the letter tool. Although its instructions required it to copy the assessed figures, the model recomputed the repayment. The tool accepted the result as a valid number.

**Design decision.** The original interface gave the model a second opportunity to determine a value that the calculator had already established. The revised [drafting tool](../mas/utils/tools.py#L815) exposes only the letter stage to the model. LangGraph supplies the case identifier and assessment through `InjectedState`. The PDF renderer populates the indicative terms table directly from these figures. The tool also returns the values to the drafting agent for use in the accompanying text.

**Refinement for standalone requests.** The first revision read figures exclusively from the compliance step. A direct request to draft a letter could skip that step, leaving the tool without an assessment. The revised implementation first checks for an existing calculation. If none is available, it invokes the [calculator](../mas/utils/calculator.py) with the case record and any applicable adjustments. If neither source is available, the tool returns an explicit instruction to withhold the letter.

**Verification.** The [original case](../mas/tests/test_letter_figures.py#L77) is now a regression fixture. The assertions require a repayment of S$4,490 for standalone drafting and compare stored letter fields against the calculator output. A separate [schema test](../mas/tests/test_letter_figures.py#L63) checks that no financial field can be supplied by the model. Together, these checks address the transfer of assessed figures into the table. The accuracy of the underlying rules and the wording of the generated prose require separate evaluation.

### 3.2 Replanning based on reviewer feedback

At the review stage, the RM can approve the draft or request a revision. The [replanning component](../mas/graph.py#L840) distinguishes three types of feedback.

| Reviewer request | Workflow response |
|---|---|
| Change an adjustable input, such as the proposed interest rate | Recalculate the assessment and regenerate the draft for review. |
| Revise the wording | Return to the drafting agent and retain the assessed figures. |
| Change a term classified as fixed | Present the reason for the restriction alongside the unchanged draft. |

**Observed behaviour.** When an RM requested “change rate to 1.2%”, the revised draft retained the previous rate. The execution trace recorded `kind=redraft` with an empty set of adjustments. This explained why the wording changed while the calculator received no new input.

**Diagnosis.** The model had identified the need for recalculation. Its response contained the decision object within explanatory text. The original parser attempted to decode the entire message as JSON. On failure, the fallback selected a wording revision, discarding the rate adjustment before the calculation stage.

**Revision to the workflow.** The [parser](../mas/graph.py#L896) first attempts to decode the complete response and then extracts an embedded JSON object if necessary. It retains only adjustable fields and converts a value such as `"1.2%"` to the numeric input `interest_rate_pct = 1.2`. The graph records this adjustment in case state so that it survives context trimming. The property assessment agent can then recalculate the terms and route the revised case through validation, drafting and renewed review. An unreadable decision or a recalculation request with no usable adjustment triggers a logged fallback to redrafting.

**Verification.** [Replayed model responses](../mas/tests/test_replan_overrides.py#L37) cover explanatory text, fenced JSON and percentage strings. The tests check that the 1.2% input survives parsing and reaches the property assessment route. A [separate calculation test](../mas/tests/test_letter_figures.py#L116) uses a 3.2% override to verify that the rate and repayment change together. [Review routing tests](../mas/tests/test_redraft_gate.py) check that both recalculated and reworded drafts return to the RM for approval.

## 4. Policy retrieval across query styles

During assessment or revision, the RM may need to verify a product condition against its source clause. Policy documents use contractual terminology that may differ from an RM’s phrasing. The retrieval pipeline combines BM25 rankings for the original and rewritten queries using Reciprocal Rank Fusion (RRF). Query rewriting improved retrieval for colloquial questions but displaced relevant clauses for some verbatim and paraphrased queries.

Inspection of the fused rankings located several displaced clauses at positions 13–19. Their presence in the candidate set motivated [listwise reranking of the top 20 candidates](../mas/utils/tools.py#L619). If the reranker returns no usable ordering, the system retains the fused ranking.

**Table 1.** Hit@5 by query style on the same 99 labelled query–clause pairs. A hit requires the reference clause to appear among the first five results.

| Query style | Queries | BM25 | With rewriting and RRF | With additional reranking |
|---|---:|---:|---:|---:|
| Verbatim | 55 | 98.2% | 94.5% | 100.0% |
| Paraphrased | 15 | 66.7% | 53.3% | 86.7% |
| Colloquial | 24 | 45.8% | 75.0% | 83.3% |
| Numeric | 5 | 100.0% | 100.0% | 100.0% |
| **Overall** | **99** | **80.8%** | **83.8%** | **93.9%** |

Relative to the fused ranking, [reranking](../mas/utils/query_rewrite.py) restored 12 previously missed clauses to the top five and displaced one previously retrieved clause. The largest gain over BM25 occurred on colloquial questions, where the reference clause appeared in the top five for **20 of 24 queries**, up from **11 of 24**. The six remaining misses involved clauses absent from the candidate pool.

## 5. Failure recovery in multi-agent execution

### 5.1 Preventing context window failures

**Operating constraint.** The internal model endpoint used during development had a 32k-token context window. A full IPA assessment could complete successfully, yet a second assessment in the same conversation could exceed the limit. This affected the revision workflow, where the RM needed to retain the case while changing a single input.

**Diagnosis.** [Development measurements](../mas/graph.py#L594) placed the drafting request at approximately 14,500 input tokens. Earlier agents accounted for about 10,800 of them. The graph appended each specialist's instructions and tool outputs to a common message history, then replayed that history at subsequent model calls. A fixed cutoff could separate a tool result from its originating call, causing the endpoint to reject the request even when its length was within budget.

**Context selection.** Within a turn, the graph now selects messages beginning at the active agent's system prompt. Calculated terms and reviewer adjustments travel separately through structured state. Across turns, [history compaction](../mas/server/stream.py#L133) preserves user requests and final assistant responses while retaining tool exchanges from the most recent turn by default. It removes older calls and results in pairs. An immediate follow-up can therefore use recent figures while an earlier rate instruction remains available in the conversation.

**Verification.** [Regression tests](../mas/tests/test_context_compaction.py#L49) compare the active segment after one and five agents, check that retained results have matching calls and verify that earlier user instructions survive compaction. In the runtime comparison in Section 6, five of 150 runs with both reliability mechanisms disabled produced explicit context-length errors. No such errors were recorded in the full configuration.

### 5.2 Recovering from tool-call formatting failures

Following a model change, a repricing response displayed three data lookups as plain text. The graph interpreted the empty structured tool-call field as completion of the turn, so none of the lookups ran. The [model adapter](../mas/utils/llm.py#L701) now recognises supported text formats, checks the requested tools against the active agent's permitted set and converts eligible calls into structured invocations. A [regression fixture](../mas/tests/test_text_tool_calls.py) reproduces the response and checks that all three lookups are recovered and their syntax removed from the visible message.

## 6. Evaluation and design implications

The end-to-end evaluation measured whether a request could be completed consistently across repeated trials and whether tasks requiring a letter produced one. The comparison varied tool-call recovery and per-agent segmentation together. Cross-turn compaction was not evaluated independently.

**Table 2.** Joint comparison of context segmentation and tool-call recovery. Each query was evaluated three times.

| Measure | Both mechanisms disabled | Full system |
|---|---:|---:|
| Queries / runs | 50 / 150 | 53 / 159 |
| Queries successful on all three trials | 56.0% | 86.8% |
| Letter delivery when a letter was expected | 60.7% | 87.5% |
| Mean tokens per run | 26,970 | 14,752 |

The full system completed all three trials for 46 of 53 queries and delivered 21 of 24 expected letters. Mean token use was 45.3% lower, while median turn latency was approximately three seconds higher. The query sets differed between configurations, and the comparison does not isolate the contribution of either mechanism.

The evaluation used synthetic borrower records and a single annotator for both reference sets. The reported outcomes measure clause retrieval and workflow execution.

Across the revision workflow, structured state preserves the information needed to reproduce the assessment. The RM can request a rate change in ordinary language, the calculator determines its numerical consequences, and the updated terms return for review even when earlier tool exchanges have been removed from the model context. A supervised evaluation with RMs could extend the current measurements by recording how often a revised letter requires further correction and how long that review takes.
