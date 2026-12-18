import numpy as np

def k_nearest_neighbors(points, query_point, k):
    """
    Find k nearest neighbors to a query point
    
    Args:
        points: List of tuples representing points [(x1, y1), (x2, y2), ...]
        query_point: Tuple representing query point (x, y)
        k: Number of nearest neighbors to return
    
    Returns:
        List of k nearest neighbor points as tuples
        When distances are tied, points appearing earlier in the input list come first.
    """
    distances = []
    for point in points:
        distance = np.sqrt(
            sum((p-q)**2 for p,q in zip(point,query_point))
        )
        distances.append(distance)
    
    sorted_points = sorted(
        zip(distances,points),
        key = lambda x:x[0]
    )
    return [point for distance,point in sorted_points[:k]]