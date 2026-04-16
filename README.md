# LSTM Text Generation — Shakespeare's Works

A word-level LSTM model trained on Shakespeare's text to generate new, coherent text from a seed input.

## Dataset

**Shakespeare's Complete Works** — local file `shakespeare.txt`

Download link: [Project Gutenberg — Shakespeare](https://www.gutenberg.org/files/100/100-0.txt)

Save the file as `shakespeare.txt` in the project root before running.

## Project Structure

```
LSTM-Text_generation/
├── lstm_text_generation.py   # Full pipeline: preprocess → model → train → generate
├── shakespeare.txt           # Dataset (download separately)
├── requirements.txt          # Dependencies
└── README.md
```

## Setup

```bash
pip install tensorflow numpy matplotlib
```

> The `requirements.txt` lists the full frozen environment. For a clean install, the three packages above are sufficient.

## How to Run

```bash
python lstm_text_generation.py
```

This will:
1. Load and preprocess the first 100,000 characters of `shakespeare.txt`
2. Build word-level sequences with `seq_len=40`
3. Train the LSTM model for up to 8 epochs
4. Plot training vs validation loss
5. Generate 50 words from the seed `"to be or not to be"`

## Pipeline Overview

### 1. Preprocessing (`preprocess`)
- Converts text to lowercase
- Removes all punctuation and numbers using regex `[^a-z\s]`

### 2. Sequence Building (`build_sequences`)
- Tokenizes text using Keras `Tokenizer`
- Creates sliding window input-output pairs of length `seq_len=40`
- Output labels are one-hot encoded with `to_categorical`

### 3. Model Architecture (`build_model`)

| Layer       | Details                        |
|-------------|--------------------------------|
| Embedding   | vocab_size → 64 dims, input_len=40 |
| LSTM        | 64 units                       |
| Dropout     | 0.2                            |
| Dense       | vocab_size units, softmax      |

- Loss: `categorical_crossentropy`
- Optimizer: `Adam`

### 4. Training (`train_model`)
- 8 epochs, batch size 128
- 10% validation split
- Loss curve plotted with matplotlib

### 5. Text Generation (`generate_text`)
- Accepts a seed string and generates `num_words` new words
- Uses **temperature scaling** to control randomness
- Uses **top-k sampling (k=5)** for more coherent output

## Text Generation Parameters

| Parameter     | Default | Effect                                      |
|---------------|---------|---------------------------------------------|
| `num_words`   | 50      | Number of words to generate                 |
| `temperature` | 0.7     | Lower = more predictable, Higher = creative |
| `seq_len`     | 40      | Context window fed to the model             |

## Sample Output

```
Seed: "to be or not to be"

to be or not to be the king of the world and the
lord of the earth and the sun of the night and the
moon of the day and the stars of the sky and the
light of the fire and the wind of the sea
```

> Output varies each run due to top-k sampling.

## Bonus — Architecture Experiments

To experiment with deeper architectures, modify `build_model` in `lstm_text_generation.py`:

```python
# Deeper model — 2 stacked LSTM layers with more units
model = Sequential([
    Embedding(vocab_size, 128, input_length=seq_len),
    LSTM(256, return_sequences=True),
    Dropout(0.3),
    LSTM(128),
    Dropout(0.2),
    Dense(vocab_size, activation='softmax')
])
```

| Architecture         | LSTM Units | Layers | Observations                        |
|----------------------|------------|--------|-------------------------------------|
| Baseline             | 64         | 1      | Fast training, decent coherence     |
| Deeper (bonus)       | 256 → 128  | 2      | Slower, better long-range structure |
| Longer sequences     | 64         | 1      | More context, needs more data       |

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib

## 📊 Results Analysis

The model generates semi-coherent text that reflects learned vocabulary and structure from the dataset. 

- The model captures common word patterns and stylistic elements of Shakespearean text.
- Some repetition and grammatical inconsistencies are observed due to limited training data (100k characters) and fewer epochs.
- Use of temperature scaling and top-k sampling improved diversity and reduced repetitive outputs.

Overall, the model demonstrates the ability to learn sequential dependencies, though longer training and larger datasets would improve coherence.

## ⚠️ Challenges Faced

- Training time constraints limited the number of epochs
- Smaller dataset size reduced long-term coherence
- Initial outputs were repetitive due to greedy decoding
- Resolved using temperature scaling and top-k sampling

## 🧠 Why LSTM?

LSTM networks are used because they can capture long-term dependencies in sequential data using memory cells and gating mechanisms. 

Unlike traditional RNNs, LSTMs mitigate the vanishing gradient problem, making them suitable for text generation tasks.

## 🚀 Future Improvements

- Train on full dataset instead of truncated 100k characters
- Increase epochs and tune hyperparameters
- Use bidirectional LSTM for better context understanding
- Replace LSTM with Transformer-based models (e.g., GPT)
- Deploy as a web app for interactive text generation

## 📈 Training Visualization

Training and validation loss curves were plotted using matplotlib to monitor model performance and detect overfitting.