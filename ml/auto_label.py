
from pathlib import Path
from collections import Counter

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

IMAGES = ROOT / "datasets/processed"
LABELS = ROOT / "datasets/labels_draft"

LABELS.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "apple": 0,
    "banana": 1,
    "pear": 2,
    "orange": 3
}

model = YOLO(str(ROOT / "models/yolo11n.pt"))

files = sorted(IMAGES.glob("*.jpg"))
counts = Counter()

for i, path in enumerate(files, 1):
    result = model.predict(
        source=str(path),
        device="cpu",
        imgsz=640,
        conf=0.15,
        verbose=False
    )[0]

    lines = []

    for box in result.boxes:
        original_id = int(box.cls.item())
        class_name = result.names[original_id]

        if class_name not in CLASSES:
            continue

        class_id = CLASSES[class_name]

        x, y, w, h = box.xywhn[0].tolist()

        lines.append(
            f"{class_id} "
            f"{x:.6f} {y:.6f} "
            f"{w:.6f} {h:.6f}"
        )

        counts[class_name] += 1

    output = LABELS / f"{path.stem}.txt"

    output.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(
        f"[{i}/{len(files)}] "
        f"{path.name}: {len(lines)} objects"
    )

print("\n=== STATISTICS ===")

for name in CLASSES:
    print(f"{name}: {counts[name]}")

print(f"Total: {sum(counts.values())}")

