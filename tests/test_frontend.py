from pathlib import Path
import shutil
from fastapi.testclient import TestClient
from app.main import create_app


def test_local_frontend(tmp_path):
    (tmp_path / 'configs').mkdir()
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / 'configs/inference.yaml', tmp_path / 'configs/inference.yaml')
    with TestClient(create_app(tmp_path)) as client:
        for path in ('/', '/history'):
            response = client.get(path)
            assert response.status_code == 200
            assert 'FruitScan AI' in response.text
            assert '/static/app.js' in response.text
        for path in ('/static/style.css', '/static/app.js'):
            assert client.get(path).status_code == 200
        assert client.get('/api/health').json()['weights_present'] is False
        assert client.get('/api/scenes').json() == []
