"""Draw the program icon (a speech waveform on a rounded square) and write tscbr/assets/tscbr.ico.

Pure standard library, so the icon can be regenerated anywhere: python tools/make_icon.py
"""

import os
import struct
import zlib

SIZES = (16, 24, 32, 48, 64, 256)
BARS = (0.30, 0.55, 0.85, 0.50, 0.70, 0.35)  # bar heights as a share of the square
TOP, BOTTOM, INK = (37, 99, 235), (29, 58, 138), (255, 255, 255)


def render(size: int, oversample: int = 4) -> bytes:
    """Return RGBA pixels, anti-aliased by drawing `oversample` times larger and averaging."""
    n = size * oversample
    radius = 0.22 * n
    bar_width = n * 0.085
    gap = (n * 0.72 - bar_width * len(BARS)) / (len(BARS) - 1)
    left = n * 0.14

    def covered(x: float, y: float):
        # rounded square
        cx = min(max(x, radius), n - radius)
        cy = min(max(y, radius), n - radius)
        if (x - cx) ** 2 + (y - cy) ** 2 > radius**2:
            return None
        for i, height in enumerate(BARS):
            x0 = left + i * (bar_width + gap)
            half = height * n * 0.36
            r = bar_width / 2
            if x0 <= x <= x0 + bar_width:
                dy = abs(y - n / 2)
                if dy <= half - r or (x - x0 - r) ** 2 + (dy - (half - r)) ** 2 <= r * r:
                    return INK
        t = y / n
        return tuple(round(a + (b - a) * t) for a, b in zip(TOP, BOTTOM))

    pixels = bytearray()
    for py in range(size):
        for px in range(size):
            r = g = b = a = 0
            for sy in range(oversample):
                for sx in range(oversample):
                    colour = covered(px * oversample + sx + 0.5, py * oversample + sy + 0.5)
                    if colour:
                        r, g, b, a = r + colour[0], g + colour[1], b + colour[2], a + 1
            total = oversample * oversample
            pixels += bytes((r // a, g // a, b // a, 255 * a // total)) if a else b"\0\0\0\0"
    return bytes(pixels)


def png(size: int, rgba: bytes) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + rgba[y * size * 4 : (y + 1) * size * 4] for y in range(size))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    images = [png(size, render(size)) for size in SIZES]
    offset = 6 + 16 * len(images)
    header = struct.pack("<HHH", 0, 1, len(images))
    for size, image in zip(SIZES, images):
        header += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(image), offset)
        offset += len(image)
    path = os.path.join(os.path.dirname(__file__), "..", "tscbr", "assets", "tscbr.ico")
    with open(path, "wb") as f:
        f.write(header + b"".join(images))
    print("wrote", os.path.normpath(path), sum(map(len, images)) + len(header), "bytes")


if __name__ == "__main__":
    main()
