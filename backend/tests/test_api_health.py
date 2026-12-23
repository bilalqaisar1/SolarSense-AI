from api_helpers import VERSION


def test_health_reports_model_available(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models": {"rgb_condition": {"available": True, "version": VERSION},
                                                   "thermal_fault": {"available": False, "version": None}}}


def test_health_reports_model_unavailable(client_no_model):
    r = client_no_model.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["models"]["rgb_condition"] == {"available": False, "version": None}


def test_models_lists_cards_without_training(client):
    cards = client.get("/api/v1/models").json()
    assert [c["task"] for c in cards] == ["rgb_condition"]
    assert cards[0]["version"] == VERSION and "training" not in cards[0]
    assert cards[0]["class_names"] == sorted(cards[0]["class_names"])


def test_cors_header_for_frontend_origin(client):
    r = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:3000"
