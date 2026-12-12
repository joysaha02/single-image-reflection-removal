from torch.utils.data import DataLoader
from data import ValImages


def main():
    val = ValImages("data/val.csv")
    print("val images:", len(val))

    x, y, path = val[0]
    print("image 0:", tuple(x.shape), tuple(y.shape), path)

    loader = DataLoader(val, batch_size=1, shuffle=False, num_workers=2)
    shapes = set()
    for x, y, path in loader:
        shapes.add(tuple(x.shape))
    print("different shapes seen:", shapes)

    small = ValImages("data/val.csv", limit=50)
    print("with limit=50:", len(small))


if __name__ == "__main__":
    main()
