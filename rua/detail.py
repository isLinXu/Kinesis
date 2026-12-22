"""Paired RGB detail features shared by cache creation and live offline inference."""
import cv2
import numpy as np


def patches(frame,low=False):
    if frame.shape!=(96,96,3) or frame.dtype!=np.uint8:
        raise ValueError("expected 96 square RGB")
    if low:
        small = cv2.resize(frame,(8,8),interpolation=cv2.INTER_AREA)
        frame = cv2.resize(small,(96,96),interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
    edge = cv2.convertScaleAbs(cv2.Laplacian(gray,cv2.CV_16S))
    planes = cv2.merge((*cv2.split(frame),edge))
    return cv2.resize(planes,(16,16),interpolation=cv2.INTER_AREA)
