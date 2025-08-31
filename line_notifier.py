from io import BytesIO
import os
import requests
from typing import Optional
from dotenv import load_dotenv
import cv2 as cv
import uuid
import queue
import threading
import time
import numpy as np
# Load environment variables
load_dotenv()

# LINE API credentials
LINE_CHANNEL_ACCESS_TOKEN = os.getenv('LINE_CHANNEL_ACCESS_TOKEN')
LINE_USER_ID = os.getenv('LINE_USER_ID')
LINE_USER_IDS_URL = os.getenv('LINE_USER_IDS_URL')

# Secrets
PUT_SECRET = os.getenv('PUT_SECRET')
FETCH_SECRET = os.getenv('FETCH_SECRET')

# LINE API endpoints
LINE_API_URL = 'https://api.line.me/v2/bot/message/push'
IMAGE_ENDPOINT = os.getenv('IMAGE_ENDPOINT')

class LineNotifier:
    def __init__(self):
        self.token = LINE_CHANNEL_ACCESS_TOKEN
        self.messages_queue = queue.Queue()
        self.running = False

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
            
            message, image = self.messages_queue.get()
            self.send_notification(message, image)
        
    def is_configured(self) -> bool:
        """Check if LINE API credentials are configured."""
        return bool(self.token)
    
    def submit_message(self, message: str, image: Optional[np.ndarray] = None):
        self.messages_queue.put((message, image))
        
    def send_notification(self, message: str, image: Optional[cv.Mat] = None) -> bool:
        """
        Send a notification message through LINE.
        
        Args:
            message: The message to send
            
        Returns:
            bool: True if the message was sent successfully, False otherwise
        """
        if not self.is_configured():
            print("LINE API credentials not configured. Check your .env file.")
            return False
            
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.token}'
        }

        messages = [{
            'type': 'text',
            'text': message
        }]

        # push image to bucket
        if image is not None:
            # create jpeg IO from image
            jpeg_bytes = cv.imencode('.jpg', image)[1].tobytes()
            img_name = f"{uuid.uuid4()}.jpg"

            requests.put(url=f"{IMAGE_ENDPOINT}?name={img_name}", data=jpeg_bytes, headers={ 'x-secret': PUT_SECRET })

            # append image to messages
            messages.append({
                'type': 'image',
                'originalContentUrl': f"{IMAGE_ENDPOINT}?name={img_name}",
                'previewImageUrl': f"{IMAGE_ENDPOINT}?name={img_name}"
            })
                
        user_ids = requests.get(LINE_USER_IDS_URL, headers={ 'x-secret': FETCH_SECRET }).json()
        datas = list(map(lambda u: { 'to': u, 'messages': messages }, user_ids))
        
        try:
            for data in datas:
                response = requests.post(LINE_API_URL, headers=headers, json=data)
                if response.status_code != 200:
                    print(f"Failed to send LINE notification: {response.text}")
                    return False
            return True
        except Exception as e:
            print(f"Error sending LINE notification: {e}")
            return False
