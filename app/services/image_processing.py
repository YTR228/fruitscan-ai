from io import BytesIO
from PIL import Image, ImageOps, ImageDraw, ImageFont, UnidentifiedImageError

COLORS = ('#ee4848', '#e7b90f', '#65ad37', '#ff8b21')


def decode_image(data):
    try:
        with Image.open(BytesIO(data)) as original:
            if original.format not in ('JPEG', 'PNG'):
                raise ValueError('Only JPEG and PNG are supported')
            if original.width * original.height > 30_000_000:
                raise ValueError('Image exceeds 30 megapixels')
            return ImageOps.exif_transpose(original).convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or damaged image') from exc


def annotate(image, detections):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    width = max(2, round(min(output.size) / 220))
    size = max(12, round(min(output.size) / 38))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        font = ImageFont.load_default()
    for d in detections:
        x1, y1, x2, y2 = d['bbox']
        color = COLORS[d['class_id']]
        text = f"{d['class_name']} {d['confidence']:.2f}"
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        _, _, tw, th = draw.textbbox((0, 0), text, font=font)
        left = max(0, min(x1, output.width - tw - 6))
        top = max(0, y1 - th - 8)
        draw.rectangle((left, top, left + tw + 6, top + th + 8), fill=color)
        draw.text((left + 3, top + 2), text, fill='black', font=font)
    return output
