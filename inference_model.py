import tensorflow as tf
from tensorflow.keras import Model

def load_inference_model(model_path="plate_lstm_ocr.keras"):

    # Load the trained CTC model
    training_model = tf.keras.models.load_model(
        model_path,
        compile=False
    )

    # -----------------------------
    # Extract inputs & y_pred layer
    # -----------------------------
    input_img = training_model.get_layer("image").input
    y_pred = training_model.get_layer("y_pred").output   # BEFORE CTC loss

    # -----------------------------
    # Build inference model
    # -----------------------------
    inference_model = Model(inputs=input_img, outputs=y_pred)

    return inference_model
