from pathlib import Path
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/raw"
DESTINATION = ROOT / "datasets/processed"

DESTINATION.mkdir(parents=True, exist_ok=True)

files = sorted(
    path for path in SOURCE.iterdir()
    if path.suffix.lower() in {".heic", ".heif", ".jpg", ".jpeg", ".png"}
)

success = 0
errors = 0

for i, path in enumerate(files, 1):
    try:
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            image.thumbnail(
                (1280, 1280),
                Image.Resampling.LANCZOS
            )

            output = DESTINATION / f"{path.stem}.jpg"

            image.save(output, "JPEG", quality=92)

        success += 1
        print(f"[{i}/{len(files)}] OK: {path.name}")

    except Exception as error:
        errors += 1
        print(f"ERROR: {path.name}: {error}")

print(f"\nConverted: {success}")
print(f"Errors: {errors}")
