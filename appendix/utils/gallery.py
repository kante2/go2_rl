from config import *
from PIL import Image, ImageDraw


def sheet(files, out, w=400, cols=3):
    h = int(w * 0.735)
    cells = []
    for path in files:
        with Image.open(path) as im:
            multi = im.width > 2 * im.height
        cells.append((path, 2 if multi else 1))
    x = y = 0
    cells.sort(key=lambda t: t[1])
    coords = []
    for path, k in cells:
        if x + k > cols:
            x = 0
            y += 1
        coords.append((path, x * w, y * (h + 23), k))
        x += k
    img = Image.new("RGB", (cols * w, (y + 1) * (h + 23)), "#eff3f7")
    draw = ImageDraw.Draw(img)
    for path, x, y, k in coords:
        with Image.open(path) as im:
            im.thumbnail((k * w - 3, h))
            img.paste(im, (x, y + 20))
        draw.text((x + 7, y + 3), path.parents[1].name[11:13] + "  " + path.stem, fill="#182a40")
    img.save(out)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        i = int(s)
        files = sorted(directory(i).glob("figures/*.png"))
        sheet([f for f in files if "_ppt" not in f.stem], S / f"review_{s}.png", 355, 4)
        sheet([f for f in files if "_ppt" in f.stem], S / f"ppt_{s}.png", 260, 4)
