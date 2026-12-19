# Local Integration Guide: Aikihub Competence Engine

This guide details how client applications integrate with the Aikihub Competence Engine.

## Architectural Boundary

The Competence Engine is an open-source, configuration-driven, adaptive competency evaluation service.

```
+-------------------------------------------------------+
|                      Client App                       |
|  (Microphone Capture, Whisper STT, Local User UI)    |
+-------------------------------------------------------+
                           |
                           | HTTP / REST (JSON)
                           v
+-------------------------------------------------------+
|               Aikihub Competence Engine               |
|  (Adaptive Session State, Evidence Extraction,        |
|   Missing Indicator Target Selection, Score Calc)     |
+-------------------------------------------------------+
```

### Key Integration Rules

1. **Audio & Voice Boundary**: Microphone capture and speech-to-text (Whisper) remain entirely within client applications. The engine accepts only text transcripts.
2. **Deterministic Governance**: Question budgets, state transitions, evidence storage, and score calculations are strictly deterministic. LLMs are bounded to evidence extraction and natural follow-up phrasing.
3. **Stateless Client Credentials**: The REST API never accepts API keys or provider configuration. Provider configuration is set via server environment variables.

---

## Local Server Startup

### Requirements

- Python 3.11+
- Installed virtual environment with dependencies (`pip install -e ".[dev]"`)

### Running the API Server

Start the engine API server locally using `uvicorn`:

```bash
source .venv/bin/activate
uvicorn competence_engine.api.app:app --host 127.0.0.1 --port 8000 --reload
```

By default, the engine runs on `http://127.0.0.1:8000`.

### Environment Configuration

Configure model providers before launching the server:

```bash
# Ollama (Default)
export COMPETENCE_ENGINE_PROVIDER=ollama
export COMPETENCE_ENGINE_MODEL=gemma4:e4b-it-qat

# OpenAI
export COMPETENCE_ENGINE_PROVIDER=openai
export COMPETENCE_ENGINE_MODEL=gpt-4o-mini
export OPENAI_API_KEY=your-api-key

# OpenRouter
export COMPETENCE_ENGINE_PROVIDER=openrouter
export COMPETENCE_ENGINE_MODEL=meta-llama/llama-3.2-3b-instruct
export OPENROUTER_API_KEY=your-api-key

# Deterministic Fake (for offline integration testing)
export COMPETENCE_ENGINE_PROVIDER=fake
```

---

## API Contract (v1 Pin)

Base URL: `http://127.0.0.1:8000`
API Version: `0.1.0`

### 1. Health Check
`GET /health`

**Response (`200 OK`):**
```json
{
  "status": "ok",
  "version": "0.1.0"
}
```

### 2. Validate Framework Competency Pack
`POST /api/v1/frameworks/validate`

Validate custom competency packs before use.

### 3. Start Interview Session
`POST /api/v1/interviews`

**Request Body:**
```json
{
  "framework_id": "star_problem_solving",
  "participant_id": "user_123"
}
```

**Response (`201 Created`):**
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

### 4. Submit Participant Response
`POST /api/v1/interviews/{session_id}/responses`

**Request Body:**
```json
{
  "text": "We had a database timeout issue during peak traffic. I checked connection pool limits and increased them."
}
```

**Response (`200 OK` - Follow-up Turn):**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "ASK",
  "turn_id": "turn_2",
  "extracted_evidence_count": 2,
  "missing_indicators": ["AC-01", "RS-02"],
  "next_question": "What specific diagnostic logs or metrics did you analyze before increasing the pool limit?",
  "is_complete": false
}
```

**Response (`200 OK` - Session Complete):**
```json
{
  "session_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "COMPLETE",
  "extracted_evidence_count": 5,
  "completion_reason": "EVIDENCE_SUFFICIENT",
  "is_complete": true
}
```

### 5. Fetch Completed Evaluation
`GET /api/v1/interviews/{session_id}/evaluation`

**Response (`200 OK`):**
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
          "quote": "database timeout issue during peak traffic",
          "explanation": "Identified the problem scenario and context."
        }
      ]
    }
  ],
  "coaching_summary": {
    "key_strength": "Clear problem statement and contextual framing.",
    "next_improvement": "Provide deeper diagnostic detail when describing actions."
  }
}
```

---

## Client Error Handling & Graceful Recovery

If the Competence Engine is offline or unreachable:
1. Health checks to `http://127.0.0.1:8000/health` will time out or fail.
2. The client application should inform the user that the engine service is unavailable and provide instructions on starting the local server.
3. Recoverable offline fallback (e.g., local fixed-question evaluation) can be preserved for uninterrupted offline practice.
