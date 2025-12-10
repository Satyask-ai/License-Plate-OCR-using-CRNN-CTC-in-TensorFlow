import numpy as np
from load_dataset import load_dataset
from data_generator import prepare_data
from model import build_model

# -----------------------------------------
# LOAD DATA
# -----------------------------------------
images, labels = load_dataset()
print("Total images loaded:", len(images))

# Prepare
X, Y, input_lengths, label_lengths, max_label_len = prepare_data(images, labels)

print("Shapes:")
print("X:", X.shape)
print("Y:", Y.shape)
print("input_lengths:", input_lengths.shape)
print("label_lengths:", label_lengths.shape)

# -----------------------------------------
# BUILD MODEL
# -----------------------------------------
model = build_model(max_label_len)

model.compile(
    optimizer="adam",
    loss=lambda y_true, y_pred: y_pred       # CTC loss returned from model
)

# -----------------------------------------
# TRAIN
# -----------------------------------------
model.fit(
    x=[X, Y, input_lengths, label_lengths],
    y=np.zeros(len(images)),      # dummy zero outputs
    batch_size=8,
    epochs=50,
    verbose=1
)

# -----------------------------------------
# SAVE MODEL
# -----------------------------------------
model.save("plate_lstm_ocr.keras")
print("MODEL SAVED SUCCESSFULLY!")
