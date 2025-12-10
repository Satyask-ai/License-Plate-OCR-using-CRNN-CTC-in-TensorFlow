import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from label_encoder import decode_label
import keras

# Allow loading Lambda (CTC) safely
keras.config.enable_unsafe_deserialization()

IMG_W = 256
IMG_H = 64

# -----------------------------
# Image Preprocessing
# -----------------------------
def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (IMG_W, IMG_H))
    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=-1)  # (64,256,1)
    img = np.expand_dims(img, axis=0)   # (1,64,256,1)

    return img


# -----------------------------
# CTC Decoding
# -----------------------------
def ctc_decode_predictions(pred):
    time_steps = pred.shape[1]
    input_len = np.ones((1,)) * time_steps

    decoded, _ = tf.keras.backend.ctc_decode(
        pred,
        input_length=input_len,
        greedy=True
    )

    seq = decoded[0].numpy()[0]
    return decode_label(seq)


# -----------------------------
# Prediction Function
# -----------------------------
def predict(image_path, model_path="plate_lstm_ocr.keras"):
    print("Loading trained model...")
    trained_model = load_model(model_path, compile=False)

    # FIX: Use the FIRST input tensor (image input)
    image_input = trained_model.inputs[0]

    # Get y_pred output (logits before CTC)
    y_pred_output = trained_model.get_layer("y_pred").output

    # Build inference model
    inference_model = tf.keras.Model(
        inputs=image_input,
        outputs=y_pred_output
    )

    print("Preprocessing image...")
    img = preprocess_image(image_path)

    print("Running prediction...")
    pred = inference_model.predict(img)

    print("Decoding...")
    text = ctc_decode_predictions(pred)

    return text


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    test_img = "lp.jpg"  # change to your image
    print(f"\nPredicting: {test_img}\n")

    try:
        result = predict(test_img)
        print("\nPredicted Plate:", result)
    except Exception as e:
        print("\nERROR:", e)
