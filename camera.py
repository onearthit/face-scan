from typing import Callable
import cv2 as cv
import time
import numpy as np


class Camera:
    def __init__(self, img_cb: Callable[[np.ndarray], None], device: int = 0):
        self._img_cb = img_cb
        self._dev = device
        self._cap = None
        self._is_running = False
        self._dummy_frame = None  # Fallback frame if camera fails

    def init_video_device(self):
        """Initialize the video device with retry logic."""
        # Try to open the camera
        for attempt in range(3):  # Try 3 times
            try:
                self._cap = cv.VideoCapture(self._dev)
                if self._cap.isOpened():
                    # Set camera properties for better performance
                    self._cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
                    self._cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
                    self._is_running = True
                    
                    # Read a test frame
                    ret, frame = self._cap.read()
                    if ret:
                        # Create a dummy frame as fallback
                        self._dummy_frame = frame.copy()
                        return
                    else:
                        print(f"Camera opened but couldn't read frame, attempt {attempt+1}/3")
                else:
                    print(f"Failed to open camera, attempt {attempt+1}/3")
                
                # Release and try again
                if self._cap:
                    self._cap.release()
                    self._cap = None
                
                time.sleep(1)  # Wait before retrying
            except Exception as e:
                print(f"Error initializing camera: {e}, attempt {attempt+1}/3")
                time.sleep(1)  # Wait before retrying
        
        # If we get here, all attempts failed
        print("Could not initialize camera after multiple attempts")
        
        # Create a dummy frame with error message
        self._dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv.putText(self._dummy_frame, "Camera not available", (50, 240), 
                  cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
    def release_video_device(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        self._is_running = False
        
    def next_frame(self):
        if not self._cap or not self._is_running:
            if self._dummy_frame is not None:
                self._img_cb(self._dummy_frame)
            return
            
        try:
            ret, frame = self._cap.read()
            if ret:
                self._img_cb(frame)
                # Update dummy frame with the latest successful frame
                self._dummy_frame = frame.copy()
            else:
                # Use the last successful frame if available
                if self._dummy_frame is not None:
                    self._img_cb(self._dummy_frame)
        except Exception as e:
            print(f"Error reading frame: {e}")
            # Use the last successful frame if available
            if self._dummy_frame is not None:
                self._img_cb(self._dummy_frame)
