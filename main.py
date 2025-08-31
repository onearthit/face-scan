import os
import cv2 as cv
import tkinter as tk
import threading
import time
from dotenv import load_dotenv

# แก้ตรงนี้ตามอุปกรณ์
from camera import Camera
from face_tracker import FaceTracker
from line_notifier import LineNotifier
from ui.main_window import MainWindow

import face_recognition
import pickle
from typing import Callable
import queue

# Load environment variables
load_dotenv()

class Face():
    def __init__(self, name: str, encoding: list[float]):
        self.name = name
        self.encoding = encoding

class FaceRecognizer:
    def __init__(self, same_face_threshold: float = 0.6, on_face_scan_result: Callable[[str | None, cv.Mat], None] = None):
        # load known faces from pickle file in data folder  
        if os.path.exists("data/known_faces.pkl"):
            with open("data/known_faces.pkl", "rb") as f:
                self.known_faces = pickle.load(f)
        else:
            self.known_faces = []
            with open("data/known_faces.pkl", "wb") as f:
                pickle.dump(self.known_faces, f)
        self.same_face_threshold = same_face_threshold
        self.on_face_scan_result = on_face_scan_result
        self.running = False
        self.messages_queue = queue.Queue()

    def start(self):
        self.thread = threading.Thread(target=self.run)
        self.running = True
        self.thread.start()

    def stop(self):
        self.running = False
        self.thread.join()

    def run(self):
        while self.running:
            if self.messages_queue.empty():
                time.sleep(1)
                continue

            face = self.messages_queue.get()
            try:
                name = self.recognize_face(face)
                self.on_face_scan_result(name, face)
            except:
                print("Unable to obtain face encoding.")

    def recognize_face(self, face: cv.Mat) -> str | None:
        face_rgb = cv.cvtColor(face, cv.COLOR_BGR2RGB)
        face_encoding = face_recognition.face_encodings(face_rgb)
        if len(face_encoding) == 0 or len(self.known_faces) == 0:
            raise Exception('No faces')
        face_encoding = face_encoding[0]
        # for known_face in self.known_faces:
        #   if face_recognition.face_distance([known_face.encoding], face_encoding)[0] < self.same_face_threshold:
        #        return known_face.name
        encodings = list(map(lambda f: f.encoding, self.known_faces))
        distances = face_recognition.face_distance(encodings, face_encoding)
        min_idx = min(range(len(distances)), key=distances.__getitem__)
        print(distances[min_idx])
        if distances[min_idx] < self.same_face_threshold:
            return self.known_faces[min_idx].name
        return None
    
    def submit_face(self, face: cv.Mat):
        self.messages_queue.put(face)
    
    def register_face(self, name: str, face: cv.Mat) -> bool:
        face_rgb = cv.cvtColor(face, cv.COLOR_BGR2RGB)
        face_encoding = face_recognition.face_encodings(face_rgb)[0]
        # save new face to known_faces
        self.known_faces.append(Face(name, face_encoding))
        with open("data/known_faces.pkl", "wb") as f:
            pickle.dump(self.known_faces, f)
        return True

class FaceScannerApp:
    def __init__(self):
        # Initialize components
        self.face_recognizer = FaceRecognizer(
            same_face_threshold=0.5,
            on_face_scan_result=self.on_face_scan_result
        )
        self.line_notifier = LineNotifier()
        
        # Current frame for UI
        self.current_frame = None
        self.last_recognized_name = None
        self.last_notification_time = 0
        self.notification_cooldown = 10  # seconds
        
        # Add tracking for detected persons
        self.detected_persons = {}  # Dictionary to track detected persons
        self.detection_timeout = 10  # Seconds before allowing re-detection of the same person
        self.stability_threshold = 5  # Number of consecutive frames a face must be detected to be considered "still"
        self.current_face_count = 0  # Counter for consecutive frames with a face
        self.last_detected_face = None  # Store the last detected face for stability check

        # Status
        self.is_registering = None
        
        # Initialize face scan
        self.face_scan = FaceTracker(
            scan_cb=self.on_face_scan,
            display_cb=self.on_display
        )
        
        # Initialize camera
        self.camera = Camera(self.handle_camera_frame)
        
        # Initialize UI
        self.root = tk.Tk()
        self.ui = MainWindow(
            self.root,
            camera_callback=self.get_current_frame,
            register_callback=self.register_face
        )

    def register_face(self, name: str):
        """Callback when a face is registered."""
        self.is_registering = { "name": name }
        
    def on_face_scan(self, face: cv.Mat):
        """Callback when a face is scanned."""
        # If we're in registration mode, this is handled by the UI
        # If we're not in recognition mode, return failed
        if not self.ui.is_recognizing:
            return 
        
        # If we're in registration mode, register the face
        if self.is_registering is not None:
            self.ui.update_scanned_face(face)
            self.ui.update_scan_status("Face detected")
            result = self.face_recognizer.register_face(self.is_registering["name"], face)
            self.ui.submit_registration_result(result)
            self.is_registering = None
        
        # If we're in recognition mode, recognize the face
        else:
            self.ui.update_scan_status("Face detected, scanning...")
            self.face_recognizer.submit_face(face)

    def on_face_scan_result(self, name: str | None, face: cv.Mat):
        if name:
            self.ui.update_scanned_face(face)
            self.ui.update_scan_status("Face detected")
            self.ui.update_scanned_name(name)
            self.line_notifier.submit_message(f"{name} ได้สแกนหน้า", face)
        else:
            self.ui.update_scanned_face(face)
            self.ui.update_scan_status("Unknown face")
            self.ui.update_scanned_name("Unknown")
            self.line_notifier.submit_message("มีบุคคลไม่ระบุตัวตนได้สแกนหน้า", face)
        
    def on_display(self, img: cv.Mat):
        """Callback when a new frame is available."""
        self.current_frame = img.copy()
        
    def get_current_frame(self):
        """Get the current frame for the UI."""
        return self.current_frame
        
    def handle_camera_frame(self, frame):
        """Route camera frames based on recognition state."""
        if self.ui.is_recognizing:
            self.face_scan.feed_image(frame)
        else:
            self.face_scan.reset_face_scanning()  # Reset face scanning state when recognition is disabled
            self.on_display(frame)
        
    def run(self):
        """Run the application."""
        try:
            # Initialize camera
            self.camera.init_video_device()
            
            # Start camera thread
            self.camera_thread = threading.Thread(target=self.camera_loop)
            self.camera_thread.daemon = True
            self.camera_thread.start()

            # Start line notifier thread
            self.line_notifier.start()

            # Start face recognizer thread
            self.face_recognizer.start()
            
            # Run UI
            self.root.mainloop()
        finally:
            # Clean up
            self.face_recognizer.stop()
            self.line_notifier.stop()
            self.camera.release_video_device()

    def camera_loop(self):
        """Camera capture loop."""
        while True:
            try:
                self.camera.next_frame()
                time.sleep(0.01)  # Small delay to reduce CPU usage
            except Exception as e:
                print(f"Camera error: {e}")
                break


if __name__ == "__main__":
    app = FaceScannerApp()
    app.run()
