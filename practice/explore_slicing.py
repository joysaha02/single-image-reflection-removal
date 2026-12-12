import torch

# A 6 x 6 grid with the numbers 0, 1, 2, ..., 35
m = torch.arange(36).reshape(6, 6)
print("The full grid:")
print(m)

# Rows 0-2 and columns 0-2: the top-left 3 x 3 window
print("\nm[0:3, 0:3]:")
print(m[0:3, 0:3])

# Rows 2-4 and columns 1-3: a 3 x 3 window from the middle
print("\nm[2:5, 1:4]:")
print(m[2:5, 1:4])
