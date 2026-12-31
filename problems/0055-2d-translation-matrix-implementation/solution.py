import numpy as np
def translate_object(points, tx, ty):
    result = []
    for x,y in points:
        new_x = x+tx
        new_y = y+ty 
        result.append([float(new_x),float(new_y)])

    return result
