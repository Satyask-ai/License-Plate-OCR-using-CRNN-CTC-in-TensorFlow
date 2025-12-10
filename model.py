import tensorflow as tf
from tensorflow.keras import layers, Model
from label_encoder import CHARS

def build_model(max_label_len):

    num_classes = len(CHARS) + 1  # +1 for CTC blank token

    # Input image (H=64, W=256)
    input_img = layers.Input(shape=(64, 256, 1), name="image")

    # -----------------------------
    # CNN FEATURE EXTRACTOR
    # -----------------------------
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((2,2))(x)         # → 32 × 128

    x = layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,2))(x)         # → 16 × 64

    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2,1))(x)         # → 8 × 64 (height reduces)

    # -----------------------------
    # RESHAPE FOR RNN (CRNN FORMAT)
    # -----------------------------
    h = x.shape[1]   # 8
    w = x.shape[2]   # 64
    c = x.shape[3]   # 256
    features = h * c  # 2048

    x = layers.Reshape((w, features))(x)  # (None, 64, 2048)

    # -----------------------------
    # BIDIRECTIONAL LSTMs
    # -----------------------------
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)

    # Output probabilities
    y_pred = layers.Dense(num_classes, activation="softmax", name="y_pred")(x)

    # -----------------------------
    # CTC INPUTS (labels + lengths)
    # -----------------------------
    labels = layers.Input(name="label", shape=(max_label_len,), dtype="int32")
    input_len = layers.Input(name="input_length", shape=(1,), dtype="int32")
    label_len = layers.Input(name="label_length", shape=(1,), dtype="int32")

    # -----------------------------
    # CTC LOSS LAYER
    # -----------------------------
    loss_out = layers.Lambda(
        lambda args: tf.keras.backend.ctc_batch_cost(*args),
        output_shape=(1,),
        name="ctc_loss"
    )([labels, y_pred, input_len, label_len])

    return Model(
        inputs=[input_img, labels, input_len, label_len],
        outputs=loss_out
    )
