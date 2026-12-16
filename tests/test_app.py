from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_overview_and_cases():
    o = client.get("/api/overview").json()
    assert o["n"] >= 2 and o["by_cancer"]["lung"] >= 1
    cases = client.get("/api/cases").json()
    assert len(cases) == o["n"]


def test_case_detail_prompts_and_fhir():
    c = client.get("/api/cases/P001").json()
    assert c["synthetic"] is True and c["documents"]
    p = client.get("/api/cases/P001/prompts").json()
    assert set(p["specialist_suffix"]) == {"radiology", "pathology", "surgery", "medical_oncology",
                                           "radiation_oncology", "supportive_care"}
    b = client.get("/api/fhir/P001").json()
    assert b["resourceType"] == "Bundle" and b["entry"][0]["resource"]["resourceType"] == "Patient"


def test_live_run_rejects_unknown_backend():
    r = client.post("/api/run/P001", json={"backend": "gpt"})
    assert r.status_code == 400
    assert client.get("/api/cases/P999").status_code == 404
