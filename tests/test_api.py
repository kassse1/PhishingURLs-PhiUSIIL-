import pytest

from phishguard import config as C

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "metadata.json").exists(),
                                reason="models not trained")


def test_api_endpoints():
    from fastapi.testclient import TestClient

    from api.app import app
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/predict/url", json={"urls": ["https://www.wikipedia.org", "http://a1b2.top/x"]})
    assert r.status_code == 200
    body = r.json()
    assert len(body) == 2 and body[0]["verdict"] in {"phishing", "legitimate"}
    assert body[0]["top_reasons"]
    r = c.get("/samples", params={"n": 3})
    assert r.status_code == 200 and len(r.json()) == 3
    r = c.post("/predict/features", json={"rows": [{"URLLength": 1}]})
    assert r.status_code == 422
    assert c.get("/").status_code == 200
