import csv
import io
import shutil
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
from app.main import create_app

class TestDetector:
    __test__ = False
    def __init__(self, empty=False):
        self.empty = empty

    def predict(self, image):
        return {'detections': [] if self.empty else [{'class_id': 2, 'class_name': 'pear', 'confidence': 0.91, 'bbox': [1, 2, 20, 25]}],
                'model_version': 'test-only', 'confidence_threshold': .25, 'inference_ms': 10.0}


def setup(root, detector=None):
    (root / 'configs').mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).resolve().parents[1] / 'configs/inference.yaml', root / 'configs/inference.yaml')
    return TestClient(create_app(root, detector))


def photo(fmt='JPEG'):
    buf = io.BytesIO()
    Image.new('RGB', (32, 32), 'white').save(buf, fmt)
    return buf.getvalue()


def predict(client, fmt='JPEG'):
    return client.post('/api/predict', files={'file': ('photo', photo(fmt))})


def test_health_and_missing_weights(tmp_path):
    client = setup(tmp_path)
    assert client.get('/api/health').json()['weights_present'] is False
    assert predict(client).status_code == 503


def test_invalid(tmp_path):
    client = setup(tmp_path, TestDetector())
    assert client.post('/api/predict', files={'file': ('bad.jpg', b'bad')}).status_code == 400
    assert predict(client, 'GIF').status_code == 400


def test_history_export_restart(tmp_path):
    client = setup(tmp_path, TestDetector())
    p = predict(client, 'PNG').json()
    assert p['counts'] == {'apple': 0, 'banana': 0, 'pear': 1, 'orange': 0}
    assert client.get(p['annotated_image']).status_code == 200
    assert client.get('/api/scenes').json() == []
    response = client.post('/api/scenes', json={'prediction_id': p['prediction_id']})
    assert response.status_code == 201
    scene = response.json()
    assert client.post('/api/scenes', json={'prediction_id': p['prediction_id']}).json()['id'] == scene['id']
    client = setup(tmp_path, TestDetector())
    assert client.get('/api/scenes').json() == [scene]
    assert client.get(scene['image']).status_code == 200
    assert client.get(p['annotated_image']).status_code == 200
    export = client.get('/api/export', params={'format': 'json', 'ids': scene['id']})
    assert export.json() == [scene]
    rows = list(csv.DictReader(io.StringIO(client.get('/api/export').text)))
    assert rows[0]['pear'] == '1'
    assert client.get('/api/export?ids=999').status_code == 404
    assert client.get('/api/export?ids=bad').status_code == 400
    assert client.delete(f"/api/scenes/{scene['id']}").status_code == 204
    assert client.get('/api/scenes').json() == []


def test_empty_scene(tmp_path):
    client = setup(tmp_path, TestDetector(empty=True))
    p = predict(client).json()
    assert p['total'] == 0
    response = client.post('/api/scenes', json={'prediction_id': p['prediction_id']})
    assert response.status_code == 201
    assert response.json()['detections'] == []
