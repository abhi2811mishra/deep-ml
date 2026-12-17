def hard_sigmoid(x: float) -> float:
    """
    Implements the Hard Sigmoid activation function.

    Args:
        x (float): Input value

    Returns:
        float: The Hard Sigmoid of the input
    """
   
    result = 0.2*x + 0.5
    if result<0:
        return 0.0
    elif result > 1:
        return 1.0
    else:
        return result
