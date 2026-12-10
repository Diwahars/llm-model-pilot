import os
from fastapi.testclient import TestClient
import api.main as api
from model_registry import Response


def test_models_endpoint():
    client = TestClient(api.app)
    response = client.get('/v1/models')
    assert response.status_code == 200
    assert response.json()['object'] == 'list'
    assert response.json()['data']


def test_completion_hides_model_choice_and_returns_routing(monkeypatch, tmp_path):
    monkeypatch.setenv('AUTOPILOT_DB_PATH', str(tmp_path / 'audit.db'))
    monkeypatch.setenv('AUTOPILOT_QUEUE_DB', str(tmp_path / 'queue.db'))
    import observability.observability as obs
    from api import queue
    monkeypatch.setattr(obs, 'DB_PATH', tmp_path / 'audit.db')
    monkeypatch.setattr(queue, 'DB', tmp_path / 'queue.db')
    config = next(iter(api.STATIC_MODEL_REGISTRY.values()))
    monkeypatch.setattr(api, 'active_registry', lambda: {'test-model': config})
    monkeypatch.setattr(api, 'route_prompt', lambda prompt, model_registry: {'tier':'tier1_simple','model_key':'test-model','model_config':config})
    monkeypatch.setattr(api, 'send_request', lambda *a, **k: Response('hello', 4, 2, 6, 12.0, 0.00001, config.model_id))
    client = TestClient(api.app)
    response = client.post('/v1/completions', json={'model':'client-selected-model','messages':[{'role':'user','content':'hello'}]})
    assert response.status_code == 200
    body = response.json()
    assert body['choices'][0]['message']['content'] == 'hello'
    assert body['routing']['model_key'] == 'test-model'
    assert body['routing']['tier'] == 'tier1_simple'


def test_routing_config_requires_admin_token(monkeypatch):
    monkeypatch.setenv('ADMIN_API_TOKEN', 'secret')
    client = TestClient(api.app)
    response = client.put('/v1/routing-config', json={'routing': {'tier1_simple': {'primary':'gpt-4o'}}})
    assert response.status_code == 401
