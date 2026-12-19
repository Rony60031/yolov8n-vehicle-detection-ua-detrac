from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import textwrap

root = Path(r"D:\Vehicle_Detection_Data\ua_detrac")
out = Path("outputs")
out.mkdir(exist_ok=True)

names = [
"MVI_39811_img00262_jpg.rf.624861173535e67fda9a20fc9103ef99.jpg",
"MVI_40152_img01561_jpg.rf.9a2f204ea00dcec449c6fd09ae251c98.jpg",
"MVI_40152_img01596_jpg.rf.c507c2fa2efe179553b804013f4578e7.jpg",
"MVI_40152_img01598_jpg.rf.7bde9f77cdf12ef74a6f516b4ea51c23.jpg",
"MVI_63544_img00815_jpg.rf.f221a4858a77fe7a77696261ae33310d.jpg"
]

cell_w, cell_h = 600, 390
sheet = Image.new("RGB", (1200, 1170), "white")
draw = ImageDraw.Draw(sheet)

for i, name in enumerate(names):

    path = root / "train" / "images" / name
    col, row = i % 2, i // 2

    x, y = col * cell_w, row * cell_h

    if not path.exists():
        draw.text((x+10, y+10), "IMAGE NOT FOUND: " + name,
                  fill="red")
        continue

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((580, 330))
        sheet.paste(img, (x+10, y+10))

    draw.text(
        (x+10, y+345),
        "\n".join(textwrap.wrap(name, 65)),
        fill="black"
    )

sheet.save(out / "empty_label_review.png")

print("CONTACT SHEET CREATED")
print((out / "empty_label_review.png").resolve())
