import pandas as pd

df = pd.read_csv(
    "RGBA_640x480_crop128_30fps.txt",
    header=None
)

print(df.head())
print(df.shape)