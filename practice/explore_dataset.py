from torch.utils.data import Dataset


class Squares(Dataset):
    def __init__(self, n):
        self.n = n               # remember how many items we have

    def __len__(self):
        return self.n            # answers: "how many items?"

    def __getitem__(self, i):
        return i, i * i          # answers: "give me item number i"


ds = Squares(5)                  # build the dataset (runs __init__ once)

print("length:", len(ds))        # calls __len__
print("item 3:", ds[3])          # calls __getitem__(3)

print("all items:")
for i in range(len(ds)):
    print("  ", ds[i])
