import string
import requests
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical

def download_dataset(url, save_path):
    response = requests.get(url)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(response.text)

def load_and_clean_text(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    text = text.lower()
    tokens = text.split()
    table = str.maketrans('', '', string.punctuation)
    tokens = [w.translate(table) for w in tokens]
    tokens = [word for word in tokens if word.isalpha()]
    return tokens

def create_sequences(tokens, seq_length):
    lines = []
    for i in range(seq_length, len(tokens)):
        seq = tokens[i-seq_length:i]
        line = ' '.join(seq)
        lines.append(line)
    return lines

def prepare_data(lines):
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(lines)
    sequences = tokenizer.texts_to_sequences(lines)
    sequences = np.array(sequences)
    
    X, y = sequences[:, :-1], sequences[:, -1]
    vocab_size = len(tokenizer.word_index) + 1
    y = to_categorical(y, num_classes=vocab_size)
    
    return X, y, tokenizer, vocab_size