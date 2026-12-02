"""Generate the QR code PNG that points at the deployed demo.

    python make_qr.py                      # uses the default URL below
    python make_qr.py https://your.url     # any other URL

Writes qr_demo.png next to this file.
"""
import sys
from pathlib import Path

import qrcode
from qrcode.constants import ERROR_CORRECT_H

DEFAULT_URL = "https://wine-pca-from-scratch.streamlit.app"
OUT = Path(__file__).resolve().parent / "qr_demo.png"


def main(url):
    qr = qrcode.QRCode(
        version=None,
        error_correction=ERROR_CORRECT_H,   # survives a projector and a phone
        box_size=16,
        border=4,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    img.save(OUT)
    print("URL : %s" % url)
    print("size: %d x %d px" % img.size)
    print("file: %s" % OUT)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_URL)
