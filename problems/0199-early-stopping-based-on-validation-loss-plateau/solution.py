def early_stopping(val_losses: list[float], patience: int = 5, min_delta: float = 0.0) -> list[bool]:
    """
    Determine at each epoch whether training should stop based on validation loss.
    
    Args:
        val_losses: List of validation losses at each epoch
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change in validation loss to qualify as improvement
    
    Returns:
        List of booleans indicating whether to stop at each epoch
    """
    best_loss = val_losses[0]
    counter = 0
    result = []
    for loss in val_losses[1:]:
        if loss<best_loss-min_delta:
            best_loss = loss
            counter = 0
        else:
            counter+=1
        result.append(counter >= patience)
    return [False] + result