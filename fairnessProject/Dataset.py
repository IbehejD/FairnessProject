from sklearn.model_selection import train_test_split
from datasets.ACSIncome.ACSIncomeProcessor import ACSIncomeProcessor
import numpy as np
import pandas as pd


class Dataset():
    def __init__(self, dataset: str, test_size: float, include_protected):
        self.dataset = dataset
        self.test_size = test_size
        self.include_protected = include_protected

    def get_dataset(self) -> list[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        def ensure_column_2d(x):
            x = np.asarray(x)
            if x.ndim == 1:
                return x.reshape(-1, 1)
            return x

        if self.dataset is None:
            X = np.random.rand(500, 4)     # 500 samples, 4 features
            y = X[:, 0] * X[:, 1] + 0.5 * X[:, 2] - \
                X[:, 3] + np.random.randn(500) * 0.1
        elif self.dataset == "law":
            df = pd.read_csv('./datasets/law_school/bar_pass_prediction.csv')
            df = df.dropna()
            # X = df['sex'].values.reshape(-1, 1)
            X = df[['ugpa', 'sex']]
            X['sex'] = X['sex'] == 1

            y = df['lsat']

            X = ensure_column_2d(X)
            y = ensure_column_2d(y)

            print(f"Law dataset loaded: {X.shape[0]} samples")
            print(f"UGPA range: {X.min():.2f} - {X.max():.2f}")
            print(f"LSAT range: {y.min():.0f} - {y.max():.0f}")

        elif self.dataset == "parkinsons":
            df = pd.read_csv('parkinsons_updrs.csv')
            print(f"Parkinson's cargado: {df.shape}")
        
        elif self.dataset == "acs_income":
            # Determine the config
            config = getattr(self, 'config', 'development')

            # Load and preprocess the ACS Income dataset
            processor = ACSIncomeProcessor(config=config)
            X, y, X_protected, identifiers = processor.load_data()
            
            # Train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=self.test_size
            )
            
            X_train_protected, X_test_protected = train_test_split(
                X_protected, test_size=self.test_size
            )
            
            print(f" ACS Income cargado: Train={X_train.shape[0]:,}, Test={X_test.shape[0]:,}")
            return X_train, X_train_protected, X_test, X_test_protected, y_train, y_test

        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size)

        if self.include_protected:
            X_train_protected = ensure_column_2d(X_train[:, 1:])
            X_test_protected = ensure_column_2d(X_test[:, 1:])
        else:
            X_train, X_train_protected = ensure_column_2d(
                X_train[:, 0]), ensure_column_2d(X_train[:, 1:])
            X_test, X_test_protected = ensure_column_2d(
                X_test[:, 0]), ensure_column_2d(X_test[:, 1:])

        return X_train, X_train_protected, X_test, X_test_protected, y_train, y_test
