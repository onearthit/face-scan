import os
import cv2 as cv
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time

class MainWindow:
    def __init__(self, root, camera_callback, register_callback, video_frame_size=(480, 360)):
        """
        Initialize the main window UI.
        
        Args:
            root: The tkinter root window
            camera_callback: Callback function to get camera frame
            register_callback: Callback function to register a face
            recognize_callback: Callback function to recognize a face
        """
        self.root = root
        self.camera_callback = camera_callback
        self.register_callback = register_callback
        self.video_frame_size = video_frame_size
        
        # Set window properties
        self.root.title("Face Recognition System")
        self.root.geometry("1000x650")
        self.root.resizable(True, True)
        self.root.attributes('-fullscreen', True)
        
        # Configure style
        self.style = ttk.Style()
        self.style.theme_use('clam')  # Use a modern theme
        
        # Configure colors
        self.bg_color = "#f0f0f0"
        self.primary_color = "#2196F3"  # Material Blue
        self.accent_color = "#FF4081"   # Material Pink
        self.text_color = "#212121"     # Dark text
        self.light_text = "#FFFFFF"     # Light text
        
        # Configure styles
        self.style.configure('TFrame', background=self.bg_color)
        self.style.configure('TLabel', background=self.bg_color, foreground=self.text_color)
        self.style.configure('TButton', 
                             background=self.primary_color, 
                             foreground=self.light_text,
                             padding=10,
                             font=('Helvetica', 10, 'bold'))
        self.style.map('TButton', 
                       background=[('active', self.accent_color)],
                       foreground=[('active', self.light_text)])
        
        # Create main frame
        self.main_frame = ttk.Frame(self.root, padding=20)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create header
        self.header_frame = ttk.Frame(self.main_frame)
        self.header_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.title_label = ttk.Label(self.header_frame, 
                                    text="Face Recognition System", 
                                    font=('Helvetica', 18, 'bold'))
        self.title_label.pack(side=tk.LEFT)
        
        # Create content frame with two columns
        self.content_frame = ttk.Frame(self.main_frame)
        self.content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left column - Camera feed
        self.camera_frame = ttk.Frame(self.content_frame, padding=10)
        self.camera_frame.pack(side=tk.LEFT)
        
        self.camera_label = ttk.Label(self.camera_frame, text="Camera Feed")
        self.camera_label.pack(pady=(0, 10))
        
        self.video_frame = ttk.Frame(self.camera_frame, borderwidth=2, relief="solid")
        self.video_frame.pack(fill=tk.BOTH, expand=True)
        
        self.video_label = ttk.Label(self.video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        # Right column - Controls
        self.controls_frame = ttk.Frame(self.content_frame, padding=10, width=400)
        self.controls_frame.pack(side=tk.RIGHT, fill=tk.Y)
        self.controls_frame.pack_propagate(False)  # Prevent shrinking
        
        # Status section
        self.status_frame = ttk.Frame(self.controls_frame)
        self.status_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.status_label = ttk.Label(self.status_frame, 
                                     text="Status: Waiting for face", 
                                     font=('Helvetica', 12))
        self.status_label.pack(fill=tk.X)
        
        self.recognition_label = ttk.Label(self.status_frame, 
                                          text="", 
                                          font=('Helvetica', 12, 'bold'))
        self.recognition_label.pack(fill=tk.X)
        
        # Scanned face section
        self.scanned_face_frame = ttk.LabelFrame(self.controls_frame, text="Scanned Face", padding=10)
        self.scanned_face_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Frame for the scanned face image
        self.scanned_face_image_frame = ttk.Frame(self.scanned_face_frame, height=150, width=150)
        self.scanned_face_image_frame.pack(pady=(0, 10))
        self.scanned_face_image_frame.pack_propagate(False)  # Keep fixed size
        
        self.scanned_face_label = ttk.Label(self.scanned_face_image_frame)
        self.scanned_face_label.pack(expand=True)
        
        # Scan status and name
        self.scan_status_label = ttk.Label(self.scanned_face_frame, 
                                         text="Scan Status: Waiting for face...",
                                         font=('Helvetica', 10))
        self.scan_status_label.pack(fill=tk.X)
        
        self.scanned_name_label = ttk.Label(self.scanned_face_frame,
                                          text="Name: -",
                                          font=('Helvetica', 10, 'bold'))
        self.scanned_name_label.pack(fill=tk.X)
        
        # Registration section
        self.register_frame = ttk.LabelFrame(self.controls_frame, text="Register New Face", padding=10)
        self.register_frame.pack(fill=tk.X, pady=(0, 20))
        
        self.name_frame = ttk.Frame(self.register_frame)
        self.name_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.name_label = ttk.Label(self.name_frame, text="Name:")
        self.name_label.pack(side=tk.LEFT, padx=(0, 10))
        
        self.name_entry = ttk.Entry(self.name_frame)
        self.name_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        self.register_button = ttk.Button(self.register_frame, 
                                         text="Register Face", 
                                         command=self.on_register)
        self.register_button.pack(fill=tk.X)
              
        # Footer
        self.footer_frame = ttk.Frame(self.main_frame)
        self.footer_frame.pack(fill=tk.X, pady=(20, 0))

        self.exit_button = ttk.Button(self.footer_frame, 
                                     text="Exit", 
                                     command=self.on_exit)
        self.exit_button.pack(side=tk.RIGHT)

        self.stop_button = ttk.Button(self.footer_frame, 
                                     text="Stop Recognition", 
                                     command=self.on_stop_recognize,
                                     state=tk.DISABLED)
        self.stop_button.pack(side=tk.RIGHT)

        self.recognize_button = ttk.Button(self.footer_frame, 
                                          text="Start Recognition", 
                                          command=self.on_recognize)
        self.recognize_button.pack(side=tk.RIGHT)
        
        # Initialize variables
        self.current_image = None
        self.is_recognizing = False
        self.recognition_thread = None
        
        # Start video update
        self.update_video()
        
    def update_video(self):
        """Update the video feed."""
        frame = self.camera_callback()

        if frame is None:
            self.root.after(16, self.update_video)  # ~60 FPS
            return
        
        # Convert to RGB for tkinter
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        # Find new video size and resize it to fit the frame
        height, width = frame.shape[:2]
        scale = min(self.video_frame_size[0] / width, self.video_frame_size[1] / height)
        new_width = int(width * scale)
        new_height = int(height * scale)

        rgb_frame = cv.resize(rgb_frame, (new_width, new_height))
        
        # Convert to PIL Image and then to PhotoImage
        pil_image = Image.fromarray(rgb_frame)
        tk_image = ImageTk.PhotoImage(image=pil_image)
        
        # Update label
        self.video_label.configure(image=tk_image)
        self.video_label.image = tk_image  # Keep a reference
            
        # Schedule next update
        self.root.after(16, self.update_video)  # ~60 FPS
        
    def on_register(self):
        """Handle registration button click."""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("Error", "Please enter a name")
            return
            
        self.registering_name = name
        self.status_label.configure(text="Status: Registering face...")
        self.register_callback(name)
        
    def submit_registration_result(self, result):
        """Submit the registration result."""
        if result:
            self.status_label.configure(text=f"Status: Registered {self.registering_name}")
            self.name_entry.delete(0, tk.END)
        else:
            self.status_label.configure(text=f"Status: Registration failed")

    def check_registration(self, name):
        """Check if registration is successful."""
        result = self.register_callback(name)
        if result:
            self.status_label.configure(text=f"Status: Registered {name}")
            self.name_entry.delete(0, tk.END)
        else:
            # Try again after a short delay
            self.root.after(100, lambda: self.check_registration(name))
        
    def on_recognize(self):
        """Handle recognition button click."""
        self.is_recognizing = True
        self.recognize_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.status_label.configure(text="Status: Recognition active")
        
        # Start recognition in a separate thread
        self.recognition_thread = threading.Thread(target=self.recognition_loop)
        self.recognition_thread.daemon = True
        self.recognition_thread.start()
        
    def on_stop_recognize(self):
        """Handle stop recognition button click."""
        self.is_recognizing = False
        self.recognize_button.configure(state=tk.NORMAL)
        self.stop_button.configure(state=tk.DISABLED)
        self.status_label.configure(text="Status: Recognition stopped")
        self.recognition_label.configure(text="")
        
    def recognition_loop(self):
        """Run recognition in a loop."""
        # We don't need to actively call recognize_callback() anymore
        # since recognition is now handled by the on_face_scan method
        # which detects faces only when they enter the frame and stay still
        while self.is_recognizing:
            # Just keep the thread alive while recognition is active
            time.sleep(0.5)
                
    def update_recognition_result(self, name):
        """Update the recognition result in the UI."""
        print(f"UI: Recognition result updated - {name}")
        self.recognition_label.configure(
            text=f"Recognized: {name}",
            font=('Helvetica', 16, 'bold'),
            foreground="#009900"  # Green color for recognition
        )
        self.status_label.configure(text="Status: Face recognized")
        
        # Schedule the result to be cleared after some time (5 seconds)
        self.root.after(5000, self.clear_recognition_result)
    
    def clear_recognition_result(self):
        """Clear the recognition result after some time."""
        # Reset to normal style but keep the text
        self.recognition_label.configure(
            font=('Helvetica', 12, 'bold'),
            foreground=self.text_color
        )
        
    def update_scanned_face(self, face_image):
        """Update the scanned face display with a new image."""
        if face_image is not None:
            # Convert to RGB for tkinter
            rgb_face = cv.cvtColor(face_image, cv.COLOR_BGR2RGB)
            
            # Resize to fit the frame (150x150)
            height, width = rgb_face.shape[:2]
            scale = min(150/width, 150/height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            resized_face = cv.resize(rgb_face, (new_width, new_height))
            
            # Convert to PIL Image and then to PhotoImage
            pil_image = Image.fromarray(resized_face)
            tk_image = ImageTk.PhotoImage(image=pil_image)
            
            # Update label
            self.scanned_face_label.configure(image=tk_image)
            self.scanned_face_label.image = tk_image  # Keep a reference
            
    def update_scan_status(self, status_text):
        """Update the scan status text."""
        self.scan_status_label.configure(text=f"Scan Status: {status_text}")
        
    def update_scanned_name(self, name):
        """Update the scanned person's name."""
        self.scanned_name_label.configure(text=f"Name: {name if name else '-'}")
        
    def on_exit(self):
        """Handle exit button click."""
        self.is_recognizing = False
        if self.recognition_thread and self.recognition_thread.is_alive():
            self.recognition_thread.join(timeout=1.0)
        self.root.destroy()
