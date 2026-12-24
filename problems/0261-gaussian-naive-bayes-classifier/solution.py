import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    epsilon = 1e-9
    classes = np.unique(y_train)

    means = {}
    variances = {}
    priors = {}

    for c in classes:

        X_c = X_train[y_train == c]

        means[c] = np.mean(X_c, axis=0)
        variances[c] = np.var(X_c, axis=0) + epsilon
        priors[c] = len(X_c) / len(X_train)

    predictions = []

    for x in X_test:

        log_probs = []

        for c in classes:

            mean = means[c]
            var = variances[c]

            log_likelihood = -0.5 * np.sum(
                np.log(2 * np.pi * var) +
                ((x - mean) ** 2) / var
            )

            log_posterior = np.log(priors[c]) + log_likelihood

            log_probs.append(log_posterior)

        predictions.append(classes[np.argmax(log_probs)])

    return np.array(predictions)
