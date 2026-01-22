from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout

def build_bilstm(vocab_size, params):
    model = Sequential([
        Embedding(input_dim=vocab_size+1, output_dim=params["embed_dim"]),
        Bidirectional(LSTM(params["units"], return_sequences=False)),
        Dropout(params["dropout"]),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
