### Bootstraping

1. ติดตั้ง Python 3.11 ก่อน

2. ติดตั้งแพ็กเกจตามนี้

    * `opencv-python`

    * `Pillow`

    * `dotenv`

    * `mediapipe`

    * `requests`

    * `face_recognition` (อาจต้องลง CMake)

3. ใน `main.py` ให้แก้ตามนี้

    * `from pi_camera import Camera` ถ้าใช้บนราสเบอรรี่พาย

    * `from camera import Camera` ถ้าใช้บน PC

### โฟลว์

ดูที่ไฟล์ [FLOW.md](FLOW.md)
