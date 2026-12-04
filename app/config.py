from pathlib import Path
from dataclasses import dataclass
import yaml

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD = 20 * 1024 * 1024
CLASSES = ('apple', 'banana', 'pear', 'orange')

@dataclass(frozen=True)
class Settings:
    weights: Path
    confidence: float
    imgsz: int
    nms_iou: float
    max_det: int

    @classmethod
    def load(cls, root: Path):
        data = yaml.safe_load((root / 'configs/inference.yaml').read_text())
        return cls(root / data['weights'], float(data['confidence']), int(data['imgsz']), float(data['nms_iou']), int(data['max_det']))
