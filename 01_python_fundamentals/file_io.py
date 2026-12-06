from pathlib import Path


def load_data(filename):
    path = Path(filename)
    content = path.read_text()
    return content


raw_text = load_data("data/airfoil_self_noise.dat")

lines = raw_text.splitlines()

rows = []

for line in lines:
    rows.append(line.split())

numeric_data = []

for row in rows:
    row_value = []
    for value in row:
        value = float(value)
        row_value.append(value)
    numeric_data.append(row_value)

 