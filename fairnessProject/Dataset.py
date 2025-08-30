from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

class Dataset():
    def __init__(self, dataset: str, test_size: float):
        self.dataset = dataset
        self.test_size = test_size

    def get_dataset(self) -> list[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.dataset is None:
            X = np.random.rand(500, 4)     # 500 samples, 4 features
            y = X[:, 0] * X[:, 1] + 0.5 * X[:, 2] - \
                X[:, 3] + np.random.randn(500) * 0.1
        elif self.dataset == "law":
            import os
            if not os.path.exists('bar_pass_prediction.csv'):
                print("Descargando LSAC dataset...")
                url = 'https://storage.googleapis.com/lawschool_dataset/bar_pass_prediction.csv'
                df = pd.read_csv(url)
                df.to_csv('bar_pass_prediction.csv', index=False)
                print("Dataset descargado!")
            else:
                df = pd.read_csv('/workspace/datasets/law_school/bar_pass_prediction.csv')


            #df = df.head(10000)

            df = df[['ugpa', 'lsat', 'sex']].dropna()

            X = df[['ugpa', 'sex']].values
            y = df['lsat'].values

            print(f"Law dataset loaded: {X.shape[0]} samples")
            print(f"UGPA range: {X.min():.2f} - {X.max():.2f}")
            print(f"LSAT range: {y.min():.0f} - {y.max():.0f}")

        elif self.dataset == "parkinsons":
            df = pd.read_csv('parkinsons_updrs.csv')
            print(f"Parkinson's cargado: {df.shape}")
        
            # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size)

        return X_train, X_test, y_train, y_test
