import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from app.config import CLASSES

class Database:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript('''
                CREATE TABLE IF NOT EXISTS scenes (
                    id INTEGER PRIMARY KEY,
                    prediction_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    annotated_path TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    model_version TEXT NOT NULL,
                    confidence_threshold REAL NOT NULL,
                    inference_ms REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY,
                    scene_id INTEGER NOT NULL REFERENCES scenes(id) ON DELETE CASCADE,
                    class_id INTEGER NOT NULL CHECK(class_id BETWEEN 0 AND 3),
                    confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
                    x1 REAL NOT NULL, y1 REAL NOT NULL,
                    x2 REAL NOT NULL, y2 REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS detections_scene ON detections(scene_id);
            ''')

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _detail(self, conn, row):
        if row is None:
            return None
        result = dict(row)
        detections = []
        counts = dict.fromkeys(CLASSES, 0)
        for item in conn.execute('SELECT * FROM detections WHERE scene_id = ? ORDER BY id', (row['id'],)):
            class_name = CLASSES[item['class_id']]
            counts[class_name] += 1
            detections.append({'class_id': item['class_id'], 'class_name': class_name, 'confidence': item['confidence'],
                               'bbox': [item['x1'], item['y1'], item['x2'], item['y2']]})
        result.update(counts=counts, total=len(detections), detections=detections,
                      image=f"/api/scenes/{row['id']}/image", annotated_image=f"/api/scenes/{row['id']}/image?annotated=true")
        return result

    def get(self, scene_id):
        with self.connect() as conn:
            return self._detail(conn, conn.execute('SELECT * FROM scenes WHERE id=?', (scene_id,)).fetchone())

    def by_prediction(self, prediction_id):
        with self.connect() as conn:
            return self._detail(conn, conn.execute('SELECT * FROM scenes WHERE prediction_id=?', (prediction_id,)).fetchone())

    def list(self, ids=None):
        with self.connect() as conn:
            if ids is None:
                rows = conn.execute('SELECT * FROM scenes ORDER BY id DESC').fetchall()
            elif not ids:
                return []
            else:
                placeholders = ','.join('?' for _ in ids)
                rows = conn.execute(f'SELECT * FROM scenes WHERE id IN ({placeholders}) ORDER BY id DESC', ids).fetchall()
            return [self._detail(conn, row) for row in rows]

    def save(self, data, image_path, annotated_path):
        with self.connect() as conn:
            row = conn.execute('SELECT * FROM scenes WHERE prediction_id=?', (data['prediction_id'],)).fetchone()
            if row is not None:
                return self._detail(conn, row)
            cursor = conn.execute('''INSERT INTO scenes (prediction_id, created_at, image_path, annotated_path, width, height,
                model_version, confidence_threshold, inference_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                (data['prediction_id'], datetime.now(timezone.utc).isoformat(), image_path, annotated_path,
                 data['width'], data['height'], data['model_version'], data['confidence_threshold'], data['inference_ms']))
            scene_id = cursor.lastrowid
            conn.executemany('''INSERT INTO detections (scene_id,class_id,confidence,x1,y1,x2,y2)
                VALUES (?, ?, ?, ?, ?, ?, ?)''', [(scene_id, d['class_id'], d['confidence'], *d['bbox']) for d in data['detections']])
            return self._detail(conn, conn.execute('SELECT * FROM scenes WHERE id=?', (scene_id,)).fetchone())

    def delete(self, scene_id):
        with self.connect() as conn:
            conn.execute('DELETE FROM scenes WHERE id=?', (scene_id,))
