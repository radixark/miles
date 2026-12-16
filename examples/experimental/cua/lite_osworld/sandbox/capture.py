"""Write the desktop's screenshot as a PNG: libX11's XGetImage, the image's cursor sprite on top, a LANCZOS resize.

    capture.py <png> [<width> <height>]   (the HARBOR_CUA_CAPTURE_COMMAND contract)
"""

import ctypes
import ctypes.util
import sys

sys.path.insert(0, "/opt/lite")
import stdio_server  # noqa: E402  # the desktop image's own control server, for its display and cursor sprite
from PIL import Image  # noqa: E402


class XImage(ctypes.Structure):
    _fields_ = (
        [(n, ctypes.c_int) for n in ("width", "height", "xoffset", "format")]
        + [("data", ctypes.c_void_p)]
        + [
            (n, ctypes.c_int)
            for n in (
                "byte_order",
                "bitmap_unit",
                "bitmap_bit_order",
                "bitmap_pad",
                "depth",
                "bytes_per_line",
                "bits_per_pixel",
            )
        ]
    )


def _x11():
    x11 = ctypes.cdll.LoadLibrary(ctypes.util.find_library("X11"))
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x11.XDefaultRootWindow.restype = ctypes.c_ulong
    x11.XGetImage.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_uint,
        ctypes.c_ulong,
        ctypes.c_int,
    ]
    x11.XGetImage.restype = ctypes.POINTER(XImage)
    x11.XDisplayWidth.argtypes = x11.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
    x11.XQueryPointer.argtypes = [ctypes.c_void_p, ctypes.c_ulong] + [ctypes.c_void_p] * 7
    return x11


def main() -> None:
    x11 = _x11()
    display = x11.XOpenDisplay(stdio_server.DISPLAY.encode())
    root = x11.XDefaultRootWindow(display)
    width, height = x11.XDisplayWidth(display, 0), x11.XDisplayHeight(display, 0)
    ximage = x11.XGetImage(display, root, 0, 0, width, height, 0xFFFFFFFF, 2).contents
    if ximage.bits_per_pixel != 32:
        raise SystemExit(f"expected a 32-bit ZPixmap, got {ximage.bits_per_pixel} bits per pixel")
    raw = ctypes.string_at(ximage.data, ximage.bytes_per_line * height)
    image = Image.frombuffer("RGB", (width, height), raw, "raw", "BGRX", ximage.bytes_per_line, 1)
    if (sprite := stdio_server._cursor_sprite()) is not None:
        pointer = [ctypes.c_ulong(), ctypes.c_ulong(), *(ctypes.c_int() for _ in range(4)), ctypes.c_uint()]
        x11.XQueryPointer(display, root, *(ctypes.byref(value) for value in pointer))
        image = stdio_server.composite_cursor(image, sprite, pointer[2].value, pointer[3].value)
    if len(sys.argv) == 4 and image.size != (int(sys.argv[2]), int(sys.argv[3])):
        image = image.resize((int(sys.argv[2]), int(sys.argv[3])), Image.LANCZOS)
    image.save(sys.argv[1], "PNG")


if __name__ == "__main__":
    main()
