import csv
import io
import json
from uuid import UUID
from typing import Literal
from fastapi import APIRouter, File, UploadFile, HTTPException, Response
from fastapi.responses import FileResponse
from app.config import CLASSES, MAX_UPLOAD
from app.schemas import SaveScene
from app.services.detector import DetectorUnavailable
from app.services.image_processing import decode_image


def create_router(db, storage, detector, settings):
    router = APIRouter(prefix='/api')

    @router.get('/health')
    def health():
        return {'status': 'ok', 'weights_present': settings.weights.is_file(), 'classes': list(CLASSES)}

    @router.post('/predict')
    def predict(file: UploadFile = File(...)):
        raw = file.file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, 'File exceeds 20 MiB')
        try:
            image = decode_image(raw)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        try:
            result = detector.predict(image)
        except DetectorUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        return storage.preview(image, result)

    @router.get('/previews/{prediction_id}/image')
    def preview_image(prediction_id: UUID, annotated: bool = False):
        path = storage.preview_image(str(prediction_id), annotated)
        if path is None or not path.is_file():
            raise HTTPException(404, 'Image not found')
        return FileResponse(path, media_type='image/jpeg')

    @router.post('/scenes', status_code=201)
    def save_scene(body: SaveScene):
        scene = storage.save(str(body.prediction_id))
        if scene is None:
            raise HTTPException(404, 'Prediction not found')
        return scene

    @router.get('/scenes')
    def history():
        return db.list()

    @router.get('/scenes/{scene_id}')
    def detail(scene_id: int):
        scene = db.get(scene_id)
        if scene is None:
            raise HTTPException(404, 'Scene not found')
        return scene

    @router.get('/scenes/{scene_id}/image')
    def scene_image(scene_id: int, annotated: bool = False):
        scene = detail(scene_id)
        path = storage.path / scene['annotated_path' if annotated else 'image_path']
        if not path.is_file():
            raise HTTPException(404, 'Image not found')
        return FileResponse(path, media_type='image/jpeg')

    @router.delete('/scenes/{scene_id}', status_code=204)
    def delete(scene_id: int):
        if not storage.delete(scene_id):
            raise HTTPException(404, 'Scene not found')
        return Response(status_code=204)

    @router.get('/export')
    def export(format: Literal['csv', 'json'] = 'csv', ids: str | None = None):
        selected = None
        if ids is not None:
            try:
                selected = list(dict.fromkeys(int(i) for i in ids.split(',')))
                if not selected or any(i <= 0 for i in selected) or len(selected) > 500:
                    raise ValueError
            except ValueError as exc:
                raise HTTPException(400, 'ids must be comma-separated positive integers (max 500)') from exc
        scenes = db.list(selected)
        if selected is not None and len(scenes) != len(selected):
            raise HTTPException(404, 'One or more scenes not found')
        headers = {'Content-Disposition': f'attachment; filename="fruitscan.{format}"'}
        if format == 'json':
            return Response(json.dumps(scenes, ensure_ascii=False, indent=2), media_type='application/json', headers=headers)
        output = io.StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow(['scene_id', 'created_at', *CLASSES, 'total', 'model_version', 'confidence_threshold', 'inference_ms'])
        for scene in scenes:
            writer.writerow([scene['id'], scene['created_at'], *(scene['counts'][c] for c in CLASSES), scene['total'],
                             scene['model_version'], scene['confidence_threshold'], scene['inference_ms']])
        return Response(output.getvalue(), media_type='text/csv', headers=headers)

    return router
