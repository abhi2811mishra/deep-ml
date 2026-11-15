import numpy as np

def disorder(apples: list) -> float:
    """
    Compute the disorder in a basket of apples.
    """
    if len(apples) == 0:
        return 0
    _,counts = np.unique(apples, return_counts = True)
    probabilities = counts/len(apples)
    entropy = -np.sum(probabilities * np.log2(probabilities))
    return entropy
    