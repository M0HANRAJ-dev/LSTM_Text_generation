import re
import numpy as np
import requests
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

def load_text():
    with open("shakespeare.txt", "r", encoding="utf-8") as f:
        text = f.read()
    return text[:100000]

def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

def build_sequences(text, seq_len=40):
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([text])
    tokens = tokenizer.texts_to_sequences([text])[0]

    vocab_size = len(tokenizer.word_index) + 1

    X, y = [], []
    for i in range(len(tokens) - seq_len):
        X.append(tokens[i:i+seq_len])
        y.append(tokens[i+seq_len])

    X = np.array(X)
    y = to_categorical(y, num_classes=vocab_size)

    return X, y, tokenizer, vocab_size

def build_model(vocab_size, seq_len):
    model = Sequential([
        Embedding(vocab_size, 64, input_length=seq_len),
        LSTM(64),
        Dropout(0.2),
        Dense(vocab_size, activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

def train_model(model, X, y):
    history = model.fit(
        X, y,
        epochs=8,
        batch_size=128,
        validation_split=0.1
    )

    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.legend()
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.show()

    return history

def generate_text(model, tokenizer, seed_text, seq_len=40, num_words=50, temperature=0.7):
    result = seed_text.split()

    index_to_word = {v: k for k, v in tokenizer.word_index.items()}

    for _ in range(num_words):
        token_seq = tokenizer.texts_to_sequences([" ".join(result[-seq_len:])])[0]
        token_seq = [0]*(seq_len-len(token_seq)) + token_seq
        token_seq = np.array(token_seq).reshape(1, seq_len)

        preds = model.predict(token_seq, verbose=0)[0]

        preds = np.log(preds + 1e-8) / temperature
        preds = np.exp(preds) / np.sum(np.exp(preds))

        top_k = 5
        indices = np.argsort(preds)[-top_k:]
        probs = preds[indices]
        probs = probs / np.sum(probs)

        next_index = np.random.choice(indices, p=probs)

        next_word = index_to_word.get(next_index, "")
        result.append(next_word)

    return " ".join(result)

if __name__ == "__main__":
    text = load_text()
    text = preprocess(text)

    X, y, tokenizer, vocab_size = build_sequences(text)

    model = build_model(vocab_size, 40)
    model.summary()

    train_model(model, X, y)

    print("\nGenerated Text:\n")
    print(generate_text(model, tokenizer, "to be or not to be"))