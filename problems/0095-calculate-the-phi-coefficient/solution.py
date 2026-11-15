import numpy as np
def phi_corr(x: list[int], y: list[int]) -> float:
    """
    Calculate the Phi coefficient between two binary variables.

    Args:
    x (list[int]): A list of binary values (0 or 1).
    y (list[int]): A list of binary values (0 or 1).

    Returns:
    float: The Phi coefficient rounded to 4 decimal places.
    """
    # Your code here
    n11 = sum(a==1 and b==1 for a,b in zip(x,y))
    n00 = sum(a==0 and b==0 for a,b in zip(x,y))
    n10 = sum(a==1 and b==0 for a,b in zip(x,y))
    n01 = sum(a==0 and b==1 for a,b in zip(x,y))

    numerator = n11*n00 - n10*n01
    denominator = np.sqrt((n10+n11)*(n00+n01)*(n01+n11)*(n00+n10))

    if denominator == 0:
        return 0.0
    val = numerator/denominator 
    return round(val,4)