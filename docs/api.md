# REST API Specification: Aikihub Competence Engine

Version: 1.0.0

## Process Configuration

The API uses one model provider selected when the process starts. Provider and
model selection are not part of interview requests.

| Variable | Purpose |
| --- | --- |
| `COMPETENCE_ENGINE_PROVIDER` | `ollama`, `openai`, `openrouter`, `anthropic`, `openai_compatible`, or `fake` |
| `COMPETENCE_ENGINE_MODEL` | Active provider model ID |
| `COMPETENCE_ENGINE_API_KEY` | Generic cloud key; takes precedence over provider-specific keys |
| `COMPETENCE_ENGINE_BASE_URL` | Optional endpoint override; required for `openai_compatible` |
| `COMPETENCE_ENGINE_TIMEOUT_SECONDS` | Request timeout; defaults to 30 seconds |

Provider-specific key aliases are `OPENAI_API_KEY`, `OPENROUTER_API_KEY`,
`ANTHROPIC_API_KEY`, and `OPENAI_COMPATIBLE_API_KEY`. Credentials are never REST
API fields. `opencode` is accepted as an alias for `openai_compatible`.

Provider failures from response submission use a stable `detail.error` code such
as `PROVIDER_AUTHENTICATION`, `PROVIDER_RATE_LIMITED`, `PROVIDER_TIMEOUT`,
`PROVIDER_UNAVAILABLE`, or `PROVIDER_MALFORMED_RESPONSE`. Errors never include an
API key or upstream response body.

## Base Endpoint

`http://localhost:8000/api/v1`

---

## Health Check

### `GET /health`

Returns service operational status.

#### Response `200 OK`
```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

---

## Frameworks & Competency Packs

### `POST /frameworks/validate`

Validates a competency pack configuration definition against the engine schema.

#### Request Body
```json
{
  "id": "star_problem_solving",
  "name": "STAR Problem Solving & Technical Incident Communication",
  "description": "Evaluates ability to communicate technical problems using Situation, Task, Action, and Result.",
  "opening_question": "Can you describe a challenging technical problem or incident you encountered recently, how you diagnosed it, and how you resolved it?",
  "max_question_budget": 4,
  "dimensions": [
    {
      "id": "situation_task",
      "name": "Situation & Task Framing",
      "weight": 0.25,
      "description": "Clearly articulates the technical context, constraints, and specific task or objective.",
      "indicators": [
        {
          "id": "ST-01",
          "description": "Describes background situation and problem context clearly.",
          "required": true
        },
        {
          "id": "ST-02",
          "description": "Explains individual responsibility or team objective.",
          "required": true
        }
      ]
    },
    {
      "id": "action_execution",
      "name": "Action & Systematic Diagnosis",
      "weight": 0.45,
      "description": "Explains concrete diagnostic steps, trade-offs evaluated, and specific actions taken.",
      "indicators": [
        {
          "id": "AC-01",
          "description": "Detail specific technical investigation or troubleshooting steps.",
          "required": true
        },
        {
          "id": "AC-02",
          "description": "Explains rationale for chosen fix or resolution path.",
          "required": true
        }
      ]
    },
    {
      "id": "result_reflection",
      "name": "Result & Impact Reflection",
      "weight": 0.30,
      "description": "Quantifies outcomes, learnings, and preventive measures taken.",
      "indicators": [
        {
          "id": "RS-01",
          "description": "States final outcome or resolution result clearly.",
          "required": true
        },
        {
          "id": "RS-02",
          "description": "Reflects on key learnings or post-incident improvements.",
          "required": false
        }
      ]
    }
  ]
}
```

#### Response `200 OK`
```json
{
  "valid": true,
  "pack_id": "star_problem_solving",
  "dimension_count": 3,
  "indicator_count": 6
}
```

#### Response `400 Bad Request`
```json
{
  "error": "INVALID_COMPETENCY_PACK",
  "message": "Total dimension weights must sum to 1.0 (got 0.85)."
}
```

---

## Interview Sessions

### `POST /interviews`

Starts a new single-competency adaptive interview session.

#### Request Body
```json
{
  "framework_id": "star_problem_solving",
  "participant_id": "user_123"
}
```

#### Response `201 Created`
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "framework_id": "star_problem_solving",
  "status": "ASK",
  "current_turn": 1,
  "question": "Can you describe a challenging technical problem or incident you encountered recently, how you diagnosed it, and how you resolved it?",
  "question_budget": 4,
  "questions_asked": 1
}
```

---

### `GET /interviews/{session_id}`

Retrieves the current state, transcript turns, and extracted evidence for an interview session.

#### Response `200 OK`
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "framework_id": "star_problem_solving",
  "status": "ASK",
  "current_turn": 1,
  "questions_asked": 1,
  "question_budget": 4,
  "turns": [
    {
      "turn_id": "turn_1",
      "question": "Can you describe a challenging technical problem or incident you encountered recently...",
      "response": null,
      "timestamp": "2026-07-31T18:00:00Z"
    }
  ],
  "evidence": []
}
```

---

### `POST /interviews/{session_id}/responses`

Submits a participant text response for the active turn, triggering evidence extraction and follow-up selection or session completion.

#### Request Body
```json
{
  "text": "We had an issue where database connections were timing out during peak traffic. I looked at connection pool settings and increased the limit, which fixed it."
}
```

#### Response `200 OK` (Next Turn / Follow-Up)
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "ASK",
  "turn_id": "turn_2",
  "extracted_evidence_count": 2,
  "missing_indicators": ["AC-01", "RS-02"],
  "next_question": "What specific diagnostic tools or logs did you inspect to confirm connection pool exhaustion before increasing the limit?",
  "is_complete": false
}
```

#### Response `200 OK` (Session Completed)
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "COMPLETE",
  "extracted_evidence_count": 5,
  "completion_reason": "EVIDENCE_SUFFICIENT",
  "is_complete": true
}
```

---

### `POST /interviews/{session_id}/complete`

Manually completes an in-progress interview session before the question budget is exhausted.

#### Response `200 OK`
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "COMPLETE",
  "completion_reason": "MANUAL_TERMINATION"
}
```

---

### `GET /interviews/{session_id}/evaluation`

Calculates and returns the deterministic evidence-grounded evaluation for a completed session.

#### Response `200 OK`
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "framework_id": "star_problem_solving",
  "overall_score": 0.82,
  "evidence_confidence": 0.83,
  "dimensions": [
    {
      "dimension_id": "situation_task",
      "name": "Situation & Task Framing",
      "score": 1.0,
      "confidence": 1.0,
      "demonstrated_indicators": ["ST-01", "ST-02"],
      "missing_indicators": [],
      "evidence": [
        {
          "indicator_id": "ST-01",
          "source_turn_id": "turn_1",
          "quote": "database connections were timing out during peak traffic",
          "explanation": "Identified the problem scenario and context."
        }
      ]
    }
  ],
  "coaching_summary": {
    "key_strength": "Clear problem statement and contextual framing of high-concurrency database issues.",
    "next_improvement": "Provide deeper diagnostic detail when describing actions taken before applying configuration changes."
  }
}
```

## Screening drill, fact checks and retakes

- **Drill pack.** `framework_id: "screening_drill"` writes the questions when the session starts, from `context`
  (a role or a pasted job description): 8 planned domain questions plus 2 adaptive depth probes that follow what the
  person just said (`turns[].probe`). Each planned question carries private notes on what a good answer covers
  (`turns[].covers`), used by the judge and never shown as "the answer". The report has no evidence dimensions.
- **Retake.** `POST /api/v1/interviews` accepts `questions: [..]`: the engine asks exactly these, in order, with no
  probes, so scores are comparable between attempts.
- **Fact check and key terms.** Turn feedback and `answers[]` in the evaluation include `correct`
  (`yes` | `no` | `unsure`; only a confident `no` caps the rating at 4) and `terms`
  (`[{term, definition}]`, one-line plain definitions of the concepts the question is about).
