# Implement your function below.

def rouge_1_score(reference: str, candidate: str) -> dict:
    """
    Compute ROUGE-1 score between reference and candidate texts.
    
    Returns a dictionary with precision, recall, and f1.
    """
    ref_tokens = reference.lower().split()
    cand_tokens = candidate.lower().split()

    ref_count = {}
    cand_count = {}

    for word in ref_tokens:
        ref_count[word] = ref_count.get(word,0)+1

    for word in cand_tokens:
        cand_count[word] = cand_count.get(word,0)+1

    overlap = 0

    for word in ref_count:
        overlap += min(ref_count[word],cand_count.get(word,0))

    precision = overlap / len(cand_tokens) if len(cand_tokens) > 0 else 0.0

    recall = overlap / len(ref_tokens) if len(ref_tokens) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1
    }