from __future__ import annotations

import requests
import cv2
import numpy as np


class ImageDownloadError(Exception):
    pass


def download_image_from_url(url: str, timeout_seconds: int = 20) -> np.ndarray:
    try:
        response = requests.get(url, timeout=timeout_seconds)
        response.raise_for_status()
    except Exception as exc:
        raise ImageDownloadError(f"Failed to download image: {exc}") from exc

    img_bytes = np.frombuffer(response.content, np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    if img is None:
        raise ImageDownloadError("Downloaded file is not a valid image for OpenCV")

    return img
