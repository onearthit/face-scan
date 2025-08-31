from typing import Callable
import cv2 as cv
import mediapipe as mp
import numpy as np
from typing import Dict, Tuple, List


class FaceTracker:
    def __init__(self, 
                 scan_cb: Callable[[cv.Mat], None],
                 display_cb: Callable[[cv.Mat], None],
                 stability_frames=30):  # Number of frames face must be still
        self._scan_cb = scan_cb
        self._display_cb = display_cb

        # Face tracking variables
        self._tracked_faces = {}  # Dictionary to store tracked faces {face_id: {position, stability_count, scanned}}
        self._stability_frames = stability_frames  # Required frames for stability
        self._stability_threshold = 15  # Pixel distance threshold for stability
        self._face_detected = False  # Track if face is in frame
        self._next_face_id = 0  # Counter for generating unique face IDs

        # Initialize MediaPipe Face Mesh
        self._mp_face_mesh = mp.solutions.face_mesh
        self._face_mesh = self._mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles

        # Key landmarks for full face detection
        # These points represent: left eye, right eye, nose tip, left mouth, right mouth
        self._key_landmarks = [33, 263, 1, 61, 291]
        self._face_orientation_threshold = 0.25  # Threshold for face orientation check

    def _get_face_center(self, landmarks, image_shape) -> Tuple[int, int]:
        """Calculate the center point of a face from its landmarks."""
        h, w = image_shape[:2]
        x_coords = [int(point.x * w) for point in landmarks.landmark]
        y_coords = [int(point.y * h) for point in landmarks.landmark]
        return (int(sum(x_coords) / len(x_coords)), int(sum(y_coords) / len(y_coords)))

    def _get_face_rect(self, landmarks, image_shape) -> Tuple[int, int, int, int]:
        """Get the bounding rectangle of a face from its landmarks."""
        h, w = image_shape[:2]
        x_coords = [int(point.x * w) for point in landmarks.landmark]
        y_coords = [int(point.y * h) for point in landmarks.landmark]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    def _is_full_face(self, landmarks) -> bool:
        """
        Check if we're seeing a full face by analyzing key facial landmarks.
        Returns True if the face is looking directly at the camera.
        """
        # Get key landmark points
        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]
        nose_tip = landmarks.landmark[1]
        left_mouth = landmarks.landmark[61]
        right_mouth = landmarks.landmark[291]

        # Check horizontal symmetry (x-coordinates should be roughly symmetric)
        left_eye_to_center = abs(left_eye.x - nose_tip.x)
        right_eye_to_center = abs(right_eye.x - nose_tip.x)
        eye_symmetry = abs(left_eye_to_center - right_eye_to_center)

        left_mouth_to_center = abs(left_mouth.x - nose_tip.x)
        right_mouth_to_center = abs(right_mouth.x - nose_tip.x)
        mouth_symmetry = abs(left_mouth_to_center - right_mouth_to_center)

        # Check if face is too tilted (using y-coordinates of eyes)
        eye_tilt = abs(left_eye.y - right_eye.y)

        # All values should be below threshold for a full face
        is_symmetric = (eye_symmetry < self._face_orientation_threshold and 
                       mouth_symmetry < self._face_orientation_threshold and
                       eye_tilt < self._face_orientation_threshold)

        # Check if all landmarks are visible (not at edge of frame)
        is_visible = (0.1 < left_eye.x < 0.9 and 
                     0.1 < right_eye.x < 0.9 and
                     0.1 < nose_tip.x < 0.9 and
                     0.1 < left_mouth.x < 0.9 and
                     0.1 < right_mouth.x < 0.9)

        return is_symmetric and is_visible

    def _match_face_to_tracked(self, face_center: Tuple[int, int]) -> str:
        """Match a detected face to previously tracked faces."""
        for face_id, face_data in self._tracked_faces.items():
            prev_center = face_data['position']
            distance = np.sqrt((face_center[0] - prev_center[0])**2 + 
                             (face_center[1] - prev_center[1])**2)
            if distance < self._stability_threshold:
                return face_id
        return None

    def feed_image(self, img: cv.Mat):
        """Process incoming frame and track faces."""
        orig_img = img.copy()
        rgb_img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        results = self._face_mesh.process(rgb_img)

        # Reset face detected flag
        self._face_detected = False
        current_faces = set()

        if results.multi_face_landmarks and len(results.multi_face_landmarks) == 1:
            self._face_detected = True
            
            for landmarks in results.multi_face_landmarks:
                # Get face center and rectangle
                face_center = self._get_face_center(landmarks, img.shape)
                face_rect = self._get_face_rect(landmarks, img.shape)

                # Check if we're seeing a full face
                is_full_face = self._is_full_face(landmarks)

                # Try to match with existing tracked face
                face_id = self._match_face_to_tracked(face_center)

                if face_id is None:
                    # New face detected
                    face_id = str(self._next_face_id)
                    self._next_face_id += 1
                    self._tracked_faces[face_id] = {
                        'position': face_center,
                        'stability_count': 0,
                        'rect': face_rect,
                        'scanned': False  # Add scanned state
                    }
                else:
                    # Update existing face
                    prev_pos = self._tracked_faces[face_id]['position']
                    distance = np.sqrt((face_center[0] - prev_pos[0])**2 + 
                                     (face_center[1] - prev_pos[1])**2)

                    # Only increment stability if we see a full face and it's stable
                    if distance < self._stability_threshold and is_full_face:
                        self._tracked_faces[face_id]['stability_count'] += 1
                    else:
                        # Reset stability count if face moves or is not full face
                        self._tracked_faces[face_id]['stability_count'] = 0

                    self._tracked_faces[face_id]['position'] = face_center
                    self._tracked_faces[face_id]['rect'] = face_rect

                current_faces.add(face_id)

                # Draw face mesh and annotations
                self._mp_drawing.draw_landmarks(
                    image=orig_img,
                    landmark_list=landmarks,
                    connections=self._mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self._mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )

                # Draw stability information and scan status
                stability_count = self._tracked_faces[face_id]['stability_count']
                is_scanned = self._tracked_faces[face_id]['scanned']
                x, y, w, h = self._tracked_faces[face_id]['rect']
                
                # Show different status based on whether face has been scanned
                if is_scanned:
                    status_text = "Already Scanned"
                    text_color = (255, 165, 0)  # Orange
                else:
                    if not is_full_face:
                        status_text = "Please look at camera"
                        text_color = (0, 0, 255)  # Red
                    else:
                        status_text = f"Stability: {stability_count}/{self._stability_frames}"
                        text_color = (0, 255, 0) if stability_count >= self._stability_frames else (0, 0, 255)
                
                cv.putText(orig_img, status_text, (x, y - 10),
                          cv.FONT_HERSHEY_SIMPLEX, 0.7,
                          text_color, 2)

                # Check if face is stable enough for scanning and hasn't been scanned yet
                if stability_count >= self._stability_frames and not is_scanned:
                    face_img = img[y:y+h, x:x+w]
                    if face_img.size > 0:  # Ensure valid face region
                        self._scan_cb(face_img)
                        self._tracked_faces[face_id]['scanned'] = True  # Mark as scanned

        if results.multi_face_landmarks and len(results.multi_face_landmarks) > 1:
            print(f"Multiple faces detected: {len(results.multi_face_landmarks)}")
            cv.putText(orig_img, "Multiple faces detected", (10, 30),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Remove faces that are no longer detected
        faces_to_remove = set(self._tracked_faces.keys()) - current_faces
        for face_id in faces_to_remove:
            del self._tracked_faces[face_id]

        # Update display
        self._display_cb(orig_img)

    def reset_face_scanning(self):
        """Reset the scanning state of all tracked faces."""
        for face_id in self._tracked_faces:
            self._tracked_faces[face_id]['scanned'] = False
            self._tracked_faces[face_id]['stability_count'] = 0
