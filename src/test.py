import numpy as np
from scipy.signal import find_peaks

x = np.array([0, 2, 1, 5, 2, 3, 1, 0])
peaks, properties = find_peaks(x, prominence=1, distance=1)

print("Peaks:", peaks)
print("Properties:", properties)