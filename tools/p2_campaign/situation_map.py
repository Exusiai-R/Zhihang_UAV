"""Dependency-light situation-map renderer for closed campaign evidence."""

from pathlib import Path
import json
import os
import tempfile

from PIL import Image, ImageDraw, ImageFont


MAP_BOUNDS = (0.0, 2000.0, -1000.0, 1000.0)
CLASS_COLORS = {
    "prius_hybrid": (28, 110, 220),
    "car_lexus": (0, 145, 120),
    "car_opel": (130, 90, 200),
    "person_white": (110, 110, 110),
    "prius_hybrid_camo": (90, 125, 45),
    "fire_truck": (210, 70, 45),
    "suv_camo": (205, 125, 20),
    "person_red": (220, 25, 55),
}


def world_to_pixel(x, y, size, margin=90, bounds=MAP_BOUNDS):
    width, height = size
    x_min, x_max, y_min, y_max = bounds
    px = margin + (float(x) - x_min) / (x_max - x_min) * (width - 2 * margin)
    py = height - margin - (float(y) - y_min) / (y_max - y_min) * (height - 2 * margin)
    return round(px), round(py)


def atomic_save(image, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=path.stem + ".", suffix=path.suffix + ".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _base_canvas(title, size, complete):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    margin = 90
    draw.rectangle((margin, margin, size[0] - margin, size[1] - margin),
                   outline=(25, 25, 25), width=2)
    for x in range(0, 2001, 250):
        px, _ = world_to_pixel(x, 0, size)
        draw.line((px, margin, px, size[1] - margin), fill=(225, 225, 225))
        draw.text((px - 12, size[1] - margin + 8), str(x), fill=(40, 40, 40), font=font)
    for y in range(-1000, 1001, 250):
        _, py = world_to_pixel(0, y, size)
        draw.line((margin, py, size[0] - margin, py), fill=(225, 225, 225))
        draw.text((12, py - 6), str(y), fill=(40, 40, 40), font=font)
    draw.text((margin, 24), title, fill=(10, 10, 10), font=font)
    draw.text((size[0] // 2 - 20, size[1] - 25), "X (m)", fill=(10, 10, 10), font=font)
    draw.text((12, 65), "Y (m)", fill=(10, 10, 10), font=font)
    x0, y0 = world_to_pixel(100, -900, size)
    x1, _ = world_to_pixel(300, -900, size)
    draw.line((x0, y0, x1, y0), fill=(0, 0, 0), width=4)
    draw.text((x0, y0 - 18), "200 m", fill=(0, 0, 0), font=font)
    if not complete:
        warning = "INCOMPLETE: suv_camo and/or person_red missing"
        draw.rectangle((size[0] - 385, 16, size[0] - 18, 42), fill=(255, 225, 225))
        draw.text((size[0] - 375, 24), warning, fill=(180, 0, 0), font=font)
    return image, draw, font


def _draw_dynamic(draw, font, size, dynamic_rows):
    legend_y = 58
    for row in dynamic_rows:
        name = str(row["class_name"])
        color = CLASS_COLORS.get(name, (0, 0, 0))
        points = [(int(p[0]), float(p[1]), float(p[2])) for p in row["points"]]
        pixels = [world_to_pixel(x, y, size) for _, x, y in points]
        if len(pixels) >= 2:
            draw.line(pixels, fill=color, width=4)
        if pixels:
            sx, sy = pixels[0]
            ex, ey = pixels[-1]
            draw.ellipse((sx - 6, sy - 6, sx + 6, sy + 6), fill=(255, 255, 255),
                         outline=color, width=3)
            draw.rectangle((ex - 5, ey - 5, ex + 5, ey + 5), fill=color)
            draw.text((sx + 8, sy - 14), "{} S t={:.1f}".format(
                name, points[0][0] * 1e-9), fill=color, font=font)
            draw.text((ex + 8, ey + 3), "{} E t={:.1f}".format(
                name, points[-1][0] * 1e-9), fill=color, font=font)
        draw.line((size[0] - 250, legend_y + 5, size[0] - 220, legend_y + 5),
                  fill=color, width=4)
        draw.text((size[0] - 212, legend_y), name, fill=color, font=font)
        legend_y += 18


def render_situation_maps(static_rows, dynamic_rows, output_directory,
                          size=(1400, 1000)):
    static_rows = tuple(static_rows)
    dynamic_rows = tuple(dynamic_rows)
    dynamic_names = {str(row["class_name"]) for row in dynamic_rows}
    complete = dynamic_names == {"suv_camo", "person_red"}
    output = Path(output_directory)

    full, draw, font = _base_canvas("Zhihang full situation map", size, complete)
    for row in static_rows:
        name = str(row["class_name"])
        color = CLASS_COLORS.get(name, (20, 20, 20))
        px, py = world_to_pixel(row["x"], row["y"], size)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=color,
                     outline=(0, 0, 0))
        draw.text((px + 8, py - 7), "{} t={:.1f}".format(
            name, int(row["first_seen_ns"]) * 1e-9), fill=color, font=font)
    _draw_dynamic(draw, font, size, dynamic_rows)
    atomic_save(full, output / "full_situation_map.png")

    dynamic, dynamic_draw, dynamic_font = _base_canvas(
        "Zhihang dynamic-target situation map", size, complete)
    _draw_dynamic(dynamic_draw, dynamic_font, size, dynamic_rows)
    atomic_save(dynamic, output / "dynamic_situation_map.png")

    report = {
        "schema_version": 1,
        "complete": complete,
        "static_count": len(static_rows),
        "dynamic_classes": sorted(dynamic_names),
        "static_targets": list(static_rows),
        "dynamic_tracks": list(dynamic_rows),
        "full_map": "full_situation_map.png",
        "dynamic_map": "dynamic_situation_map.png",
        "bounds_m": list(MAP_BOUNDS),
    }
    (output / "situation_map_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
