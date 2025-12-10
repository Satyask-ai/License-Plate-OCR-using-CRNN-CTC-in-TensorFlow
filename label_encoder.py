import string

# Characters seen in license plates
CHARS = string.ascii_uppercase + "0123456789- "

# Create character-index mappings
char_to_idx = {c: i for i, c in enumerate(CHARS)}
idx_to_char = {i: c for i, c in enumerate(CHARS)}

# Blank token for CTC
blank_label = len(CHARS)

def encode_label(label):
    """Encode text to integer IDs."""
    encoded = []
    for c in label.upper():
        if c in char_to_idx:
            encoded.append(char_to_idx[c])
        # Skip unknown chars silently (important for stability)
    return encoded

def decode_label(indices):
    """Decode model output to string."""
    result = ""
    for idx in indices:
        if idx == blank_label:
            continue
        result += idx_to_char.get(idx, "")
    return result
