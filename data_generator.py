import numpy as np
from label_encoder import encode_label, blank_label

# CNN downsamples width: 256 → 128 → 64 → 64
DOWNSAMPLE_FACTOR = 4

def prepare_data(images, labels, img_w=256, img_h=64):

    # 1. reshape images
    X = np.array(images).reshape(-1, img_h, img_w, 1).astype("float32") / 255.0

    # 2. encode labels
    encoded = [encode_label(lbl) for lbl in labels]
    label_lengths = np.array([len(lbl) for lbl in labels])

    max_len = max(label_lengths)

    # 3. pad labels
    Y = np.ones((len(labels), max_len), dtype=np.int32) * blank_label
    for i, lbl in enumerate(encoded):
        Y[i, :len(lbl)] = lbl

    # 4. compute input_length
    time_steps = img_w // DOWNSAMPLE_FACTOR       # FIXED
    input_lengths = np.ones((len(labels), 1), dtype=np.int32) * time_steps

    label_lengths = label_lengths.reshape(-1, 1).astype("int32")

    return X, Y, input_lengths, label_lengths, max_len
