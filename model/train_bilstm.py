import numpy as np

def train_model(model, X_train, y_train, params):
    # 🔧 FIX: ensure numeric labels
    if y_train.dtype == object:
        from sklearn.preprocessing import LabelEncoder
        encoder = LabelEncoder()
        y_train = encoder.fit_transform(y_train)

    y_train = np.array(y_train).astype("float32")

    history = model.fit(
        X_train,
        y_train,
        epochs=1,
        batch_size=params["batch_size"],
        verbose=0
    )

    return history.history["loss"][-1]
