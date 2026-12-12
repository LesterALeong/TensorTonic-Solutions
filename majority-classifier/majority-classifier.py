import numpy as np

def majority_classifier(y_train: list, X_test: list) -> np.ndarray:
    """
    Returns a one-dimensional NumPy array.
    """
    # Write code here
    counts = {}
    for label in y_train:
        counts[label] = counts.get(label, 0) + 1
    majority = None 
    best_count = 0
    for label, count in counts.items():
        if count > best_count:
            majority = label 
            best_count = count 
    predictions = [majority for _ in X_test]
    return np.array(predictions, dtype=int)