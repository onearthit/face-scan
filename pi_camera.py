from typing import Callable
import cv2 as cv
import time
import numpy as np
from picamera2 import Picamera2

class Camera:
    def __init__(self, img_cb: Callable[[np.ndarray], None]):
        self._img_cb = img_cb
        self._cap = None
        self._is_running = False
        self._dummy_frame = None  # Fallback frame if camera fails

    def init_video_device(self):
        """Initialize the video device with retry logic."""
        try:
            self._cap = Picamera2()
            self._cap.start()

            # Enable continous autofocus
            self._cap.set_controls({"AfMode": 2, "AfTrigger": 0})
            self._is_running = True
        except Exception as e:
            print(f"Error initializing camera: {e}")
        
        # Create a dummy frame with error message
        self._dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(self._dummy_frame, "Camera not available", (50, 240), 
                  cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    def release_video_device(self):
        if self._cap:
            self._cap.stop()
            self._cap = None
        self._is_running = False
        
    def next_frame(self):
        if not self._cap or not self._is_running:
            if self._dummy_frame is not None:
                self._img_cb(self._dummy_frame)
            return
            
        try:
            frame = self._cap.capture_array()
            bgr_frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
            self._img_cb(bgr_frame)
        except Exception as e:
            print(f"Error reading frame: {e}")
            # Use the last successful frame if available
            if self._dummy_frame is not None:
                self._img_cb(self._dummy_frame)
