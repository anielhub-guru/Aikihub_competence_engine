# How the Competence Engine Works

This document explains the core architecture, configuration system, question lifecycle, evidence extraction mechanism, and interview flow control in the **Aikihub Competence Engine**.

---

## 1. Configuration-Driven Competency Packs

The engine does not hardcode questions or rubrics for specific job roles. Instead, it is **configuration-driven**. You configure different interviews (e.g., *Project Manager*, *Data Analyst*, *DevOps Engineer*) by creating **Competency Pack** JSON/YAML files.

### Anatomy of a Competency Pack

A pack defines:
- **`id` & `name`**: Unique identifier and display title (e.g. `pm_stakeholder_management`).
- **`opening_question`**: The initial prompt used to kick off the interview.
- **`max_question_budget`**: Maximum number of turns/questions allowed (e.g. 4 to 6).
- **`dimensions`**: The core competency areas evaluated (each assigned a relative weight summing to 1.0).
- **`indicators`**: Specific, observable behavioral criteria under each dimension, marked as `required` or optional.

```json
{
  "id": "data_analyst_sql_metrics",
  "name": "Data Analyst: Technical Problem Solving & Metrics",
  "opening_question": "Can you describe a complex dataset you analyzed recently, the business metric you formulated, and how you validated the data quality?",
  "max_question_budget": 5,
  "dimensions": [
    {
      "id": "data_validation",
      "name": "Data Quality & Tooling",
      "weight": 0.40,
      "indicators": [
        {
          "id": "DV-01",
          "description": "Explains tools used (e.g. SQL, Python, Tableau) and data cleaning process.",
          "required": true
        },
        {
          "id": "DV-02",
          "description": "Identified missing or dirty data and explained how it was handled.",
          "required": true
        }
      ]
    },
    {
      "id": "business_impact",
      "name": "Business Metric & Insight Delivery",
      "weight": 0.60,
      "indicators": [
        {
          "id": "BI-01",
          "description": "Formulated a concrete metric aligned with business goals.",
          "required": true
        },
        {
          "id": "BI-02",
          "description": "Quantified business outcome or stakeholder decision made based on insight.",
          "required": true
        }
      ]
    }
  ]
}
```

Starting an interview session for any role is as simple as passing the desired `framework_id` to `POST /api/v1/interviews`.

---

## 2. Question Lifecycle: How Questions are Added & Managed

You **do not** need to write or manage large banks of 50+ static questions.

### Opening Question vs. Dynamic Follow-ups

| Question Type | How It Is Managed |
| :--- | :--- |
| **Opening Question** | Configured statically per Competency Pack in the `"opening_question"` field. Sets the initial topic context. |
| **Follow-up Questions** | **Generated dynamically at runtime by the LLM** based on missing evidence indicators. |

### How Dynamic Follow-ups Work

1. **Gap Analysis:** When the candidate responds, the engine extracts demonstrated evidence and computes which indicators remain **missing**.
2. **Target Selection:** The engine deterministically selects the highest-priority missing indicator (e.g., if the candidate explained their data tools but forgot to mention how they handled missing data, the engine targets indicator `DV-02`).
3. **Targeted Phrasing:** The engine instructs the LLM to format a natural, conversational follow-up question grounded in the candidate's previous response, specifically probing for the missing indicator.

---

## 3. Answer Evaluation: Why Model Answers Are Not Required

**The engine does NOT require sample or model answers.**

### Why Model Answers are Avoided
Candidates express real-world experiences in endless valid ways. Checking against a rigid answer key fails in conversational interviews.

### How Evidence Extraction Works Instead
1. **Rubric-Guided LLM Extraction:** The LLM acts as an **Evidence Extractor**. It reads candidate responses against the pack’s behavioral indicators (e.g., *"Identified missing or dirty data and explained how it was handled"*).
2. **Verbatim Quote Linking:** When evidence is detected, the engine extracts the candidate's **exact verbatim quote** as proof and links it to `source_turn_id`.
3. **Deterministic Scoring:** The LLM **does not** compute the final score. The score is calculated deterministically by aggregating weighted demonstrated indicators:
   $$\text{Dimension Score} = \frac{\text{Sum of Demonstrated Indicator Weights}}{\text{Total Dimension Indicator Weights}}$$
4. **Evidence-Sufficiency Confidence:** Confidence measures how complete the evidence is (observed vs. required indicators), separate from candidate proficiency.

---

## 4. Interview Flow Control & Off-Topic Prevention

A common challenge in AI interviewing is preventing the bot or candidate from drifting off-topic.

### How the Engine Keeps Interviews Focused

```
Candidate Response ──► Evidence Extractor ──► Unresolved Gaps ──► Target Selector ──► LLM Phraser ──► Focused Follow-Up
```

1. **No Open-Ended Chat Prompts:** The LLM is never told to "chat with the user." In every turn, it receives a specific target indicator to probe.
2. **Automatic Off-Topic Recovery:** If a candidate gives an off-topic or vague response, no evidence is extracted. On the next turn, the engine identifies the same missing indicator and steers the candidate right back to the core skill.
3. **Dynamic Shifting Upon Competence:** As soon as evidence for Indicator A is demonstrated, the engine's target selector automatically shifts focus to Indicator B or C.
4. **Early Termination on Evidence Completeness:** If a candidate demonstrates all required indicators in 2 turns, the engine triggers `EVIDENCE_SUFFICIENT` and completes the session early.

---

## 5. Multi-Stage Interviews & Checklist Anchors

In many real-world interviews, you need to check off specific stages (e.g., *Stage 1: Tool Check / Background*, *Stage 2: Technical Deep Dive*, *Stage 3: Soft Skills*).

### Architectural Approaches for Multi-Stage Flows

#### Approach A: Multi-Dimension Single Pack (V1 Native)
Include separate dimensions for each checklist stage in a single pack (e.g., *Dimension 1: Tool Familiarity*, *Dimension 2: Incident Diagnosis*, *Dimension 3: Preventative Measures*). As the candidate answers, the engine systematically moves through missing indicators across all dimensions.

#### Approach B: Sequential Multi-Pack Orchestration (Recommended for Distinct Stages)
For longer interviews with distinct phases, the client application runs a sequence of single-competency sessions:
- **Session 1 (Stage 1):** `data_analyst_screening` (Opening Question: *"Tell us about your tech stack and data tools"*, Budget: 2 turns)
- **Session 2 (Stage 2):** `data_analyst_case_study` (Opening Question: *"Describe a complex data problem you solved"*, Budget: 4 turns)

This gives each interview stage its own dedicated anchor question, question budget, and distinct evaluation report.

#### Approach C: Multi-Anchor / Composite Pack Pattern (Future Roadmap)
A composite pack extension where a pack defines explicit multi-stage anchors:
```json
{
  "stages": [
    {
      "stage_id": "tool_check",
      "anchor_question": "What data visualization software and database tools are you fluent in?",
      "indicators": ["TC-01", "TC-02"]
    },
    {
      "stage_id": "problem_solving",
      "anchor_question": "Can you describe a time when data was corrupted or missing during an analysis?",
      "indicators": ["PS-01", "PS-02"]
    }
  ]
}
```
When Stage 1 indicators are satisfied (or its budget is reached), the engine transitions to Stage 2 and fires Stage 2's explicit anchor question.
