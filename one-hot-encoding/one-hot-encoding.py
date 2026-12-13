import numpy as np

def one_hot(y: list, num_classes=None) -> np.ndarray:
    """
    Returns a NumPy array with shape (N, K).
    """
    # Write code here
    if num_classes is None: # safeguard if num classes is none
        largest = y[0]
        for label in y:
            if label > largest:
                largest = label
        num_classes = largest + 1
        
    one_hot = []
    for label in y:
        row = [0.0] * num_classes
        row[label] = 1.0
        one_hot.append(row)

    return np.array(one_hot)

    

    

    