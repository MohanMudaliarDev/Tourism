from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("tourism_project/data/tourism.csv", index_col=0)

# Unnecessary columns: row index and unique identifier carry no signaldf = pd.read_csv("tourism_project/data/tourism.csv")
df = df.drop(columns=["Unnamed: 0", "CustomerID"], errors="ignore")
df = df.drop_duplicates()

# Strip whitespace in text columns and fix inconsistent labels
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].astype(str).str.strip()
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# stratify=y keeps the (imbalanced) failure ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(df['Gender'].value_counts(), '\n', df['MaritalStatus'].value_counts())
print("Data prepared: train/test splits written.")
print("Type values kept as:", sorted(X["Type"].unique()))
