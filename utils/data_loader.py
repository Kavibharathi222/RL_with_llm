import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

def load_data(path, max_len=100, num_words=5000):
    df = pd.read_csv(path)
    texts = df['review'].values
    labels = df['sentiment'].values

    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len, padding='post')

    X_train, X_val, y_train, y_val = train_test_split(
        padded, labels, test_size=0.2, random_state=42
    )
    return X_train, X_val, y_train, y_val, tokenizer.word_index
