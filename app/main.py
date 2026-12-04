from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.config import ROOT, Settings
from app.database import Database
from app.routes.api import create_router
from app.services.detector import Detector
from app.services.storage import Storage


def create_app(root: Path = ROOT, detector=None):
    settings = Settings.load(root)
    db = Database(root / 'storage/fruits.db')
    storage = Storage(root / 'storage', db)
    app = FastAPI(title='FruitScan AI', version='0.1.0')
    app.include_router(create_router(db, storage, detector if detector is not None else Detector(settings), settings))

    assets = Path(__file__).resolve().parent
    app.mount('/static', StaticFiles(directory=assets / 'static'), name='static')

    @app.get('/', include_in_schema=False)
    @app.get('/history', include_in_schema=False)
    def index():
        return FileResponse(assets / 'templates/index.html', media_type='text/html')

    return app


app = create_app()
