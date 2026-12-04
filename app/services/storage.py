import json
import shutil
from threading import Lock
from uuid import uuid4
from app.config import CLASSES
from app.services.image_processing import annotate

class Storage:
    def __init__(self, path, database):
        self.path = path
        self.database = database
        self.lock = Lock()
        for folder in ('originals', 'annotated', 'previews'):
            (path / folder).mkdir(parents=True, exist_ok=True)

    def preview(self, image, result):
        pid = str(uuid4())
        folder = self.path / 'previews' / pid
        folder.mkdir()
        counts = dict.fromkeys(CLASSES, 0)
        for d in result['detections']:
            counts[d['class_name']] += 1
        data = {**result, 'prediction_id': pid, 'width': image.width, 'height': image.height,
                'counts': counts, 'total': len(result['detections']), 'image': f'/api/previews/{pid}/image',
                'annotated_image': f'/api/previews/{pid}/image?annotated=true'}
        try:
            image.save(folder / 'original.jpg', quality=95)
            annotate(image, result['detections']).save(folder / 'annotated.jpg', quality=95)
            (folder / 'result.json').write_text(json.dumps(data), encoding='utf-8')
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        return data

    def save(self, pid):
        with self.lock:
            old = self.database.by_prediction(pid)
            if old is not None:
                return old
            folder = self.path / 'previews' / pid
            if not (folder / 'result.json').is_file():
                return None
            data = json.loads((folder / 'result.json').read_text(encoding='utf-8'))
            original = f'originals/{pid}.jpg'
            annotated = f'annotated/{pid}.jpg'
            try:
                shutil.copyfile(folder / 'original.jpg', self.path / original)
                shutil.copyfile(folder / 'annotated.jpg', self.path / annotated)
                scene = self.database.save(data, original, annotated)
            except Exception:
                (self.path / original).unlink(missing_ok=True)
                (self.path / annotated).unlink(missing_ok=True)
                raise
            shutil.rmtree(folder, ignore_errors=True)
            return scene

    def preview_image(self, pid, annotated):
        filename = 'annotated.jpg' if annotated else 'original.jpg'
        path = self.path / 'previews' / pid / filename
        if path.is_file():
            return path
        scene = self.database.by_prediction(pid)
        if scene:
            return self.path / scene['annotated_path' if annotated else 'image_path']
        return None

    def delete(self, scene_id):
        with self.lock:
            scene = self.database.get(scene_id)
            if not scene:
                return False
            self.database.delete(scene_id)
            (self.path / scene['image_path']).unlink(missing_ok=True)
            (self.path / scene['annotated_path']).unlink(missing_ok=True)
            return True
