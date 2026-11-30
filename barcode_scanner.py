import cv2
import numpy as np
import zxingcpp


REPEAT_SCAN_GAP_SECONDS = 1.0
DECODE_INTERVAL_SECONDS = 0.2


def decode_linear_barcode(frame):
    formats = zxingcpp.BarcodeFormat.AllLinear
    decoded = zxingcpp.read_barcodes(frame, formats=formats)
    if decoded:
        return decoded[0], 1.0

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    decoded = zxingcpp.read_barcodes(
        enhanced,
        formats=formats,
        try_denoise=True,
    )
    if decoded:
        return decoded[0], 1.0

    enlarged = cv2.resize(
        enhanced,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )
    decoded = zxingcpp.read_barcodes(
        enlarged,
        formats=formats,
        try_denoise=True,
    )
    if decoded:
        return decoded[0], 2.0
    return None, 1.0

class BarcodeScanGate:
    def __init__(self, rearm_seconds=REPEAT_SCAN_GAP_SECONDS):
        self.rearm_seconds = rearm_seconds
        self.last_barcode = ""
        self.last_seen_at = 0.0

    def should_count(self, barcode, now):
        if not barcode:
            return False
        is_new_scan = (
            barcode != self.last_barcode
            or now - self.last_seen_at >= self.rearm_seconds
        )
        self.last_barcode = barcode
        self.last_seen_at = now
        return is_new_scan
