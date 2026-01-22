def evaluate_model(model, X_val, y_val):
    loss, acc = model.evaluate(X_val, y_val, verbose=0)
    return acc
