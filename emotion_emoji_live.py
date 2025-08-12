import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your saved model
model = load_model('final_emotion_recognition_model.h5')
print(model.summary())
print("Model input shape:", model.input_shape)  # Should be (None, 48, 40, 1)

# Emotion labels and their corresponding emojis (text-based)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
emoji_dict = {
    'Angry': '>:(',
    'Disgust': ':P',
    'Fear': ':-O',
    'Happy': ':)',
    'Sad': ':(',
    'Surprise': ':O',
    'Neutral': ':|'
}

# Initialize face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]

        # Resize ROI to model input size (width=40, height=48)
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi_gray = roi_gray.astype('float32') / 255.0
        roi_gray = np.expand_dims(roi_gray, axis=0)   # add batch dim
        roi_gray = np.expand_dims(roi_gray, axis=-1)  # add channel dim

        prediction = model.predict(roi_gray, verbose=0)
        max_index = int(np.argmax(prediction))
        predicted_emotion = emotion_labels[max_index]
        emoji_to_show = emoji_dict[predicted_emotion]

        # Draw rectangle and put emotion + emoji text
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        text = f"{predicted_emotion} {emoji_to_show}"
        cv2.putText(frame, text, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Emotion Recognition with Emoji', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
