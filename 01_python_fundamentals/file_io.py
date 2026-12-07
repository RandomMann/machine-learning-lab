from pathlib import Path


def load_data(filename):
    path = Path(filename)
    try:
        raw_text = path.read_text()
    except FileNotFoundError:
        return None
    rows = []
    numeric_data = []
    lines = raw_text.splitlines()
    for line in lines:
        rows.append(line.split())
    for row in rows:
        row_value = []
        for value in row:
            try:
                value = float(value)
            except ValueError:
                return None
            row_value.append(value)
        numeric_data.append(row_value)
    return numeric_data

data = load_data("data/airfoil_self_noise.dat")

if data is not None:
    print(len(data))
    print(len(data[0]))
    print(data[0])
else:
    print("File can not be found or value invalided")







