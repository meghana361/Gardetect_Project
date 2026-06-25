# """preprocessing/video_stream.py"""
# import cv2, os, numpy as np
# from typing import Generator, Tuple

# class VideoStream:
#     def __init__(self, source_type: str, source_path: str, frame_skip: int = 3):
#         self.source_type = source_type.lower()
#         self.source_path = source_path
#         self.frame_skip  = max(1, frame_skip)
#         self._cap        = None

#     def open(self) -> bool:
#         if self.source_type == "image":
#             return os.path.exists(self.source_path)
#         self._cap = cv2.VideoCapture(self.source_path)
#         if self.source_type == "rtsp":
#             self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
#         return self._cap.isOpened()

#     def frames(self) -> Generator[Tuple[np.ndarray, int], None, None]:
#         if self.source_type == "image":
#             frame = cv2.imread(self.source_path)
#             if frame is not None:
#                 yield frame, 0
#             return
#         if self._cap is None or not self._cap.isOpened():
#             return
#         idx = 0
#         while True:
#             ret, frame = self._cap.read()
#             if not ret: break
#             if idx % self.frame_skip == 0:
#                 yield frame, idx
#             idx += 1

#     def release(self):
#         if self._cap:
#             self._cap.release(); self._cap = None

"""preprocessing/video_stream.py"""

import cv2
import os
import numpy as np
from typing import Generator, Tuple


class VideoStream:

    def __init__(self, source_type: str, source_path: str, frame_skip: int = 3):
        self.source_type = source_type.lower()
        self.source_path = source_path
        self.frame_skip = max(1, frame_skip)
        self._cap = None

    def open(self):

        if self.source_type == "image":
            return os.path.exists(self.source_path)

        self._cap = cv2.VideoCapture(self.source_path)

        # Reduce latency for network streams
        if self.source_type in ["rtsp", "mobile"]:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        return self._cap.isOpened()

    def frames(self) -> Generator[Tuple[np.ndarray, int], None, None]:

        if self.source_type == "image":
            frame = cv2.imread(self.source_path)

            if frame is not None:
                yield frame, 0

            return

        if self._cap is None or not self._cap.isOpened():
            return

        idx = 0

        while True:

            ret, frame = self._cap.read()

            if not ret:
                break

            if idx % self.frame_skip == 0:
                yield frame, idx

            idx += 1

    def release(self):

        if self._cap:
            self._cap.release()
            self._cap = None