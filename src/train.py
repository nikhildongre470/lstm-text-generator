import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

def generate_text(model, tokenizer, seq_length, seed_text, n_words):
    result = []
    in_text = seed_text
    
    for _ in range(n_words):
        encoded = tokenizer.texts_to_sequences([in_text])[0]
        encoded = pad_sequences([encoded], maxlen=seq_length, truncating='pre')
        
        y_pred = np.argmax(model.predict(encoded, verbose=0), axis=-1)
        
        out_word = ''
        for word, index in tokenizer.word_index.items():
            if index == y_pred:
                out_word = word
                break
        
        in_text += ' ' + out_word
        result.append(out_word)
        
    return ' '.join(result)