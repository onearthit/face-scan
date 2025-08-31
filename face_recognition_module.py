import os
import pickle
import cv2 as cv
import numpy as np
import mediapipe as mp
from typing import Dict, List, Tuple, Optional, Union
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Constants
FACE_RECOGNITION_CONFIDENCE = float(os.getenv('FACE_RECOGNITION_CONFIDENCE', '50.0'))
SMILE_THRESHOLD = float(os.getenv('SMILE_THRESHOLD', '0.3'))  # Lower threshold to make smile detection more sensitive
FACES_DIR = os.path.join('data', 'faces')
MODELS_DIR = os.path.join('data', 'models')

# Ensure directories exist
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def calculate_mouth_aspect_ratio(landmarks, image_w, image_h):
    """
    Calculate the mouth aspect ratio (MAR) from face landmarks.
    
    Args:
        landmarks: MediaPipe face landmarks
        image_w: Image width
        image_h: Image height
        
    Returns:
        float: Mouth aspect ratio
    """
    # Define mouth landmarks (reference: MediaPipe Face Mesh)
    # Outer lip landmarks
    mouth = [
        landmarks[61],  # Mouth upper lip left
        landmarks[291], # Mouth upper lip right
        landmarks[0],   # Mouth left corner
        landmarks[17],  # Mouth upper lip top
        landmarks[13],  # Mouth lower lip bottom
        landmarks[14],  # Mouth lower lip top
        landmarks[78],  # Mouth bottom lip left
        landmarks[308], # Mouth bottom lip right
    ]

    # Convert normalized coordinates to pixel coordinates
    mouth = [(int(point.x * image_w), int(point.y * image_h)) for point in mouth]

    # Calculate distances
    # Horizontal distance between mouth corners
    mouth_width = np.linalg.norm(np.array(mouth[2]) - np.array(mouth[0]))
    
    # Vertical distances between upper and lower lips
    mouth_height = np.linalg.norm(np.array(mouth[4]) - np.array(mouth[3]))

    # Avoid division by zero
    if mouth_width == 0:
        return 0

    # Calculate mouth aspect ratio
    mar = mouth_height / mouth_width
    return mar

class FaceRecognizer:
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize drawing utils for annotations
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize face recognizer
        self.recognizer = cv.face.LBPHFaceRecognizer_create()
        
        # Dictionary to map label IDs to names
        self.label_names = {}
        self.next_label_id = 0
        
        # Load existing model if available
        self.model_path = os.path.join(MODELS_DIR, 'face_recognizer.yml')
        self.labels_path = os.path.join(MODELS_DIR, 'face_labels.pkl')
        
        # For smile detection
        self.avg_mar = 0
        self.slow_thres = 0.91  # Smoothing factor for MAR
        
        self.load_recognizer()

    def load_recognizer(self) -> None:
        """Load the face recognizer model and labels."""
        # Load labels
        if os.path.exists(self.labels_path):
            try:
                with open(self.labels_path, 'rb') as f:
                    data = pickle.load(f)
                    self.label_names = data['label_names']
                    self.next_label_id = data['next_label_id']
            except Exception as e:
                print(f"Error loading face labels: {e}")
                self.label_names = {}
                self.next_label_id = 0
        
        # Load model
        if os.path.exists(self.model_path):
            try:
                self.recognizer.read(self.model_path)
            except Exception as e:
                print(f"Error loading face recognizer model: {e}")
                # Reinitialize recognizer if loading fails
                self.recognizer = cv.face.LBPHFaceRecognizer_create()

    def save_recognizer(self) -> None:
        """Save the face recognizer model and labels."""
        # Save model
        self.recognizer.write(self.model_path)
        
        # Save labels
        data = {
            'label_names': self.label_names,
            'next_label_id': self.next_label_id
        }
        with open(self.labels_path, 'wb') as f:
            pickle.dump(data, f)

    def detect_faces(self, image: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], List]:
        """
        Detect faces in the image using MediaPipe.
        
        Args:
            image: The image to detect faces in
            
        Returns:
            Tuple containing:
            - List of face rectangles (x, y, w, h)
            - List of face landmarks
        """
        # Convert to RGB for MediaPipe
        rgb_image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        
        # Get image dimensions
        image_h, image_w = rgb_image.shape[:2]
        
        # Process the image and find faces
        results = self.face_mesh.process(rgb_image)
        
        face_rects = []
        face_landmarks = []
        
        if results.multi_face_landmarks:
            for landmarks in results.multi_face_landmarks:
                # Get bounding box for the face
                face_coords = [(int(point.x * image_w), int(point.y * image_h)) for point in landmarks.landmark]
                x_values = [coord[0] for coord in face_coords]
                y_values = [coord[1] for coord in face_coords]
                x_min, x_max = min(x_values), max(x_values)
                y_min, y_max = min(y_values), max(y_values)
                
                # Create face rectangle (x, y, w, h)
                face_rect = (x_min, y_min, x_max - x_min, y_max - y_min)
                face_rects.append(face_rect)
                face_landmarks.append(landmarks)
        
        return face_rects, face_landmarks

    def is_smiling(self, landmarks, image_w, image_h) -> bool:
        """
        Determine if a face is smiling based on mouth aspect ratio.
        
        Args:
            landmarks: MediaPipe face landmarks
            image_w: Image width
            image_h: Image height
            
        Returns:
            bool: True if smiling, False otherwise
        """
        # Calculate mouth aspect ratio (MAR)
        mar = calculate_mouth_aspect_ratio(landmarks.landmark, image_w, image_h)
        
        # Smooth MAR value
        self.avg_mar = self.avg_mar * self.slow_thres + mar * (1 - self.slow_thres)
        
        # Print debug information
        print(f"MAR: {mar:.4f}, Avg MAR: {self.avg_mar:.4f}, Threshold: {SMILE_THRESHOLD}")
        
        # Determine if the person is smiling based on MAR
        is_smiling = self.avg_mar > SMILE_THRESHOLD
        if is_smiling:
            print("SMILE DETECTED!")
        
        return is_smiling

    def register_face(self, name: str, face_image: np.ndarray) -> bool:
        """
        Register a new face with the given name.
        
        Args:
            name: The name of the person
            face_image: The image containing the face
            
        Returns:
            bool: True if registration was successful, False otherwise
        """
        # Detect faces
        face_rects, face_landmarks = self.detect_faces(face_image)
        
        if len(face_rects) == 0:
            return False
        
        # Use the first detected face
        face_rect = face_rects[0]
        
        # Extract face region
        x, y, w, h = face_rect
        gray = cv.cvtColor(face_image, cv.COLOR_BGR2GRAY)
        face_roi = gray[y:y+h, x:x+w]
        
        # Resize to a standard size
        face_roi = cv.resize(face_roi, (100, 100))
        
        # Check if name already exists
        label_id = None
        for lid, lname in self.label_names.items():
            if lname == name:
                label_id = lid
                break
        
        # If name doesn't exist, create a new label ID
        if label_id is None:
            label_id = self.next_label_id
            self.label_names[label_id] = name
            self.next_label_id += 1
        
        # Save face image
        face_dir = os.path.join(FACES_DIR, name)
        os.makedirs(face_dir, exist_ok=True)
        
        # Count existing images
        existing_images = len([f for f in os.listdir(face_dir) if f.endswith('.jpg')])
        face_path = os.path.join(face_dir, f"{name}_{existing_images + 1}.jpg")
        
        # Save face image
        cv.imwrite(face_path, face_roi)
        
        # Update recognizer
        faces = []
        labels = []
        
        # Load all face images
        for label_id, name in self.label_names.items():
            face_dir = os.path.join(FACES_DIR, name)
            if os.path.exists(face_dir):
                for filename in os.listdir(face_dir):
                    if filename.endswith('.jpg'):
                        img_path = os.path.join(face_dir, filename)
                        face_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
                        if face_img is not None:
                            faces.append(face_img)
                            labels.append(label_id)
        
        # Train recognizer
        if len(faces) > 0:
            self.recognizer.train(faces, np.array(labels))
            self.save_recognizer()
            return True
        
        return False
    
    def recognize_face(self, face_image: np.ndarray) -> Optional[str]:
        """
        Recognize a face in the given image.
        
        Args:
            face_image: The image containing the face (can be either a full frame or a face region)
            
        Returns:
            Optional[str]: The name of the recognized person, or None if not recognized
        """
        # Add debug logging
        print(f"Face recognition called with image shape: {face_image.shape}")
        
        if face_image is None:
            print("Error: Face image is None")
            return None
            
        # Check if the image is a face region or a full frame
        if min(face_image.shape[:2]) < 50:
            # This is likely already a face region, use it directly
            face_roi = face_image
            print("Using provided face region directly")
        else:
            # This is a full frame, detect faces first
            print("Detecting faces in full frame")
            face_rects, face_landmarks = self.detect_faces(face_image)
            
            if len(face_rects) == 0:
                print("No faces detected in the image")
                return None
            
            # Get image dimensions
            image_h, image_w = face_image.shape[:2]
            
            # Use the first detected face instead of requiring a smile
            face_rect = face_rects[0]
            print(f"Using detected face at {face_rect}")
            
            # Extract face region
            x, y, w, h = face_rect
            face_roi = face_image[y:y+h, x:x+w]
            print(f"Extracted face region with shape: {face_roi.shape}")

        # If image was empty discard it
        if any(map(lambda x: x == 0, face_roi.shape)):
            return
        
        # Convert to grayscale if needed
        if len(face_roi.shape) == 3:
            gray_roi = cv.cvtColor(face_roi, cv.COLOR_BGR2GRAY)
        else:
            gray_roi = face_roi
        
        # Resize to a standard size
        gray_roi = cv.resize(gray_roi, (100, 100))
        
        try:
            # Predict
            label_id, confidence = self.recognizer.predict(gray_roi)
            
            # Print debug information
            print(f"Recognition label: {self.label_names[label_id]}")
            print(f"Recognition confidence: {confidence}, threshold: {FACE_RECOGNITION_CONFIDENCE}")
            
            # Lower confidence is better in OpenCV's LBPHFaceRecognizer
            if confidence < FACE_RECOGNITION_CONFIDENCE and label_id in self.label_names:
                return self.label_names[label_id]
        except Exception as e:
            print(f"Error recognizing face: {e}")
        
        return None
    
    def delete_face(self, name: str) -> bool:
        """
        Delete a registered face.
        
        Args:
            name: The name of the person to delete
            
        Returns:
            bool: True if deletion was successful, False otherwise
        """
        face_dir = os.path.join(FACES_DIR, name)
        
        if not os.path.exists(face_dir):
            return False
            
        try:
            # Delete face images
            for filename in os.listdir(face_dir):
                file_path = os.path.join(face_dir, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
            
            # Remove directory
            os.rmdir(face_dir)
            
            # Remove from label names
            label_id_to_remove = None
            for lid, lname in self.label_names.items():
                if lname == name:
                    label_id_to_remove = lid
                    break
            
            if label_id_to_remove is not None:
                del self.label_names[label_id_to_remove]
            
            # Retrain recognizer
            faces = []
            labels = []
            
            # Load all face images
            for label_id, name in self.label_names.items():
                face_dir = os.path.join(FACES_DIR, name)
                if os.path.exists(face_dir):
                    for filename in os.listdir(face_dir):
                        if filename.endswith('.jpg'):
                            img_path = os.path.join(face_dir, filename)
                            face_img = cv.imread(img_path, cv.IMREAD_GRAYSCALE)
                            if face_img is not None:
                                faces.append(face_img)
                                labels.append(label_id)
            
            # Train recognizer
            if len(faces) > 0:
                self.recognizer.train(faces, np.array(labels))
                self.save_recognizer()
            else:
                # Reinitialize recognizer if no faces left
                self.recognizer = cv.face.LBPHFaceRecognizer_create()
            
            return True
        except Exception as e:
            print(f"Error deleting face: {e}")
            return False
    
    def get_registered_names(self) -> List[str]:
        """
        Get a list of registered face names.
        
        Returns:
            List[str]: List of registered names
        """
        return list(set(self.label_names.values()))
    
    def draw_face_annotations(self, image: np.ndarray) -> np.ndarray:
        """
        Draw face annotations on the image.
        
        Args:
            image: The image to draw annotations on
            
        Returns:
            np.ndarray: The annotated image
        """
        # Make a copy of the image
        annotated_image = image.copy()
        
        # Detect faces
        face_rects, face_landmarks = self.detect_faces(image)
        
        # Get image dimensions
        image_h, image_w = image.shape[:2]
        
        smile_count = 0
        
        if face_landmarks:
            for i, landmarks in enumerate(face_landmarks):
                # Check if the person is smiling
                is_smiling = self.is_smiling(landmarks, image_w, image_h)
                
                if is_smiling:
                    label = "Smiling"
                    color = (0, 255, 0)  # Green
                    smile_count += 1
                else:
                    label = "Not Smiling"
                    color = (0, 0, 255)  # Red
                
                # Draw the face mesh annotations on the image
                self.mp_drawing.draw_landmarks(
                    image=annotated_image,
                    landmark_list=landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                )
                
                # Get bounding box for the face
                x, y, w, h = face_rects[i]
                
                # Draw bounding box around the face
                cv.rectangle(annotated_image, (x, y), (x + w, y + h), color, 2)
                
                # Put the label above the face rectangle
                cv.putText(annotated_image, label, (x, y - 10),
                          cv.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Display the number of smiling people
            cv.putText(annotated_image, f"Smiles: {smile_count}", (10, 30),
                      cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        else:
            # No faces detected
            cv.putText(annotated_image, "No faces detected", (10, 30),
                      cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        return annotated_image
