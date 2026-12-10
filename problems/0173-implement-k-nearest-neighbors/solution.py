import numpy as np

def k_nearest_neighbors(points, query_point, k):
    distancewithpoint = []
    for point in points:
        distancewithpoint.append((np.sqrt(np.sum((np.array(point)- np.array(query_point))**2)) , point))

    sorted_data = sorted(distancewithpoint)

    result = []
    for i in range (k):
        result.append(sorted_data[i][1])

    return result

    

