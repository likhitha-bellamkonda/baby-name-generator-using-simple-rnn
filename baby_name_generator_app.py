import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# -----------------------------
# Load model and data
# -----------------------------

model = load_model("baby_name_rnn.keras")

with open("char_to_idx.pkl", "rb") as f:
    char_to_idx = pickle.load(f)

with open("idx_to_char.pkl", "rb") as f:
    idx_to_char = pickle.load(f)

with open("max_len.pkl", "rb") as f:
    max_len = pickle.load(f)

chars = list(char_to_idx.keys())


# -----------------------------
# Name Generation Function
# -----------------------------

def generate_name(start_letter="a"):
    name = start_letter.lower()

    for i in range(20):

        encoded = [
            char_to_idx[ch]
            for ch in name
            if ch in char_to_idx
        ]

        padded = pad_sequences(
            [encoded],
            maxlen=max_len,
            padding="pre"
        )

        pred = model.predict(padded, verbose=0)
        pred = pred[0]

        next_idx = np.random.choice(
            range(len(chars)),
            p=pred
        )

        next_char = idx_to_char[next_idx]

        if next_char == ".":
            break

        name += next_char

    return name.capitalize()


# -----------------------------
# Streamlit UI
# -----------------------------

st.set_page_config(page_title="Baby Name Generator")

st.title("👶 Baby Name Generator using Simple RNN")

st.write(
    "Generate unique baby names using Deep Learning."
)

start_letter = st.text_input(
    "Enter Starting Letter",
    value="A"
)

num_names = st.slider(
    "Number of Names",
    1,
    20,
    5
)

if st.button("Generate Names"):

    st.subheader("Generated Names")

    for i in range(num_names):
        generated = generate_name(start_letter)

        st.success(generated)