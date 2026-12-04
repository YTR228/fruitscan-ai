import hashlib
from threading import Lock
from app.config import CLASSES


class DetectorUnavailable(RuntimeError):
    pass


class Detector:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.version = None
        self.lock = Lock()

    def predict(self, image):
        with self.lock:
            if self.model is None:
                if not self.settings.weights.is_file():
                    raise DetectorUnavailable(
                        "Model weights are not installed yet."
                    )

                from ultralytics import YOLO

                model = YOLO(str(self.settings.weights))
                names = model.names

                if tuple(names[i] for i in range(len(names))) != CLASSES:
                    raise DetectorUnavailable(
                        "Model classes do not match FruitScan classes."
                    )

                self.version = hashlib.sha256(
                    self.settings.weights.read_bytes()
                ).hexdigest()

                self.model = model

            result = self.model.predict(
                source=image,
                device="cpu",
                imgsz=self.settings.imgsz,
                conf=self.settings.confidence,
                iou=self.settings.nms_iou,
                agnostic_nms=True,
                max_det=self.settings.max_det,
                verbose=False
            )[0]

            detections = []

            for box in result.boxes:
                class_id = int(box.cls.item())
                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "class_id": class_id,
                    "class_name": CLASSES[class_id],
                    "confidence": float(box.conf.item()),
                    "bbox": [
                        max(0., min(x1, image.width)),
                        max(0., min(y1, image.height)),
                        max(0., min(x2, image.width)),
                        max(0., min(y2, image.height))
                    ]
                })

            return {
                "detections": detections,
                "model_version": self.version,
                "inference_ms": float(result.speed["inference"]),
                "confidence_threshold": self.settings.confidence
            }