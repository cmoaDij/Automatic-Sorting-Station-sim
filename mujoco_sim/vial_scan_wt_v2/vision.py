"""Image processing for two 640 x 480 RGB cameras at the presentation pose."""
import cv2
import numpy as np

# One representative of each bin within the calibrated J6 interval.
OFFSETS = tuple(range(-120,229,12))


class InvalidView(ValueError):
    """An RGB frame is missing or inconsistent with the issued trajectory."""


def overhead_crop(rgb):
    # Include the wrist sensor housing, which turns with the tool, and exclude the racks.
    roi = rgb[230:470,164:404]
    return cv2.resize(cv2.cvtColor(roi,cv2.COLOR_RGB2GRAY),(80,80),interpolation=cv2.INTER_AREA)


def wrist_crop(rgb):
    # Shaft band below the cap, with both outer edges for photometric normalization.
    return cv2.cvtColor(rgb[240:320,294:374],cv2.COLOR_RGB2GRAY)
