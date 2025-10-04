from fastapi.testclient import TestClient

from nasa_exoplanet.webapp import app

def test_status_endpoint():
    client = TestClient(app)
    r = client.get('/api/status')
    assert r.status_code == 200
    js = r.json()
    for key in ['service','model_trained','feature_count']:
        assert key in js


def test_prompt_endpoint():
    client = TestClient(app)
    r = client.get('/api/prompt')
    assert r.status_code == 200
    js = r.json()
    assert 'prompt' in js
    assert 'AI/ML NASA Exoplanet Detection Challenge' in js['prompt']
