"""Integration tests for REST API endpoints."""

from fastapi.testclient import TestClient

from competence_engine.api.app import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_validate_framework_success() -> None:
    payload = {
        "id": "valid_pack",
        "name": "Valid Pack",
        "description": "Desc",
        "opening_question": "Question?",
        "max_question_budget": 3,
        "dimensions": [
            {
                "id": "dim1",
                "name": "Dim 1",
                "weight": 1.0,
                "description": "desc",
                "indicators": [{"id": "IND-01", "description": "desc", "required": True}],
            }
        ],
    }
    response = client.post("/api/v1/frameworks/validate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["valid"] is True
    assert data["pack_id"] == "valid_pack"


def test_validate_framework_invalid() -> None:
    payload = {
        "id": "invalid_pack",
        "name": "Invalid Pack",
        "description": "Desc",
        "opening_question": "Question?",
        "dimensions": [
            {
                "id": "dim1",
                "name": "Dim 1",
                "weight": 0.5,
                "description": "desc",
                "indicators": [{"id": "IND-01", "description": "desc", "required": True}],
            }
        ],
    }
    response = client.post("/api/v1/frameworks/validate", json=payload)
    assert response.status_code == 400
    assert response.json()["detail"]["error"] == "INVALID_COMPETENCY_PACK"


def test_full_api_interview_flow() -> None:
    # 1. Start session
    start_resp = client.post(
        "/api/v1/interviews",
        json={"framework_id": "star_problem_solving", "participant_id": "api_user"},
    )
    assert start_resp.status_code == 201
    session_data = start_resp.json()
    session_id = session_data["session_id"]
    assert session_data["status"] == "ASK"

    # 2. Submit response 1
    resp1 = client.post(
        f"/api/v1/interviews/{session_id}/responses",
        json={
            "text": "I faced a situation with database timeouts. My task was to investigate context."
        },
    )
    assert resp1.status_code == 200
    assert resp1.json()["status"] == "ASK"

    # 3. Submit response 2 (sufficient)
    resp2 = client.post(
        f"/api/v1/interviews/{session_id}/responses",
        json={
            "text": "I debugged the action logs, evaluated trade-offs rationale, resolved the result, and wrote a learning post-mortem."
        },
    )
    assert resp2.status_code == 200
    assert resp2.json()["status"] == "COMPLETE"

    # 4. Get evaluation
    eval_resp = client.get(f"/api/v1/interviews/{session_id}/evaluation")
    assert eval_resp.status_code == 200
    eval_data = eval_resp.json()
    assert eval_data["overall_score"] > 0.8
    assert "coaching_summary" in eval_data


def test_drill_and_retake_over_http() -> None:
    drill = client.post("/api/v1/interviews", json={"framework_id": "screening_drill", "context": "Chef."})
    assert drill.status_code == 201
    assert len(drill.json()["plan"]) == 8

    retake = client.post(
        "/api/v1/interviews",
        json={"framework_id": "screening_drill", "context": "Chef.", "questions": ["First?", "Second?"]},
    )
    body = retake.json()
    assert [item["question"] for item in body["plan"]] == ["First?", "Second?"]
    reply = client.post(f"/api/v1/interviews/{body['session_id']}/responses", json={"text": "a reasonably long answer here"})
    assert reply.json()["next_question"] == "Second?"
    assert reply.json()["terms"] == [] and reply.json()["correct"] is None
