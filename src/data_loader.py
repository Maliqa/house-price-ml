import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load housing dataset from CSV file
    """
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_data("data/housing.csv")
    print(df.head())
    print("\nColumns:", df.columns.tolist())
