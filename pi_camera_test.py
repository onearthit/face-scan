from picamera2 import Picamera2

picam2 = Picamera2()
picam2.start()
while True:
    image = picam2.capture_array()
    print(image.shape)
    # image can be passed to OpenCV/TensorFlow
