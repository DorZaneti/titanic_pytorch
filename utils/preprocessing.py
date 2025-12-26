"""
Preprocessing Pipeline for Titanic Data

Transforms raw data into clean numbers for the neural network
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


class TitanicPreprocessor:

    def __init__(self):
        """Initialize the preprocessor"""
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.age_medians = {}
        self.fare_median = None
        self.embarked_mode = None

    def fit(self, df):
        df = df.copy()

        # Store medians for missing value imputation
        self.age_medians = df.groupby(['Pclass', 'Sex'])['Age'].median().to_dict()
        self.fare_median = df['Fare'].median()
        self.embarked_mode = df['Embarked'].mode()[0] if 'Embarked' in df.columns else 'S'

        # Apply transformations to get feature names
        df_temp = self._engineer_features(df)
        df_temp = self._handle_missing_values(df_temp)
        df_temp = self._encode_categorical(df_temp)

        # Determine feature columns
        drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Survived']
        self.feature_columns = [col for col in df_temp.columns if col not in drop_cols]

        # Learn scaling parameters AFTER creating FamilySize
        numerical_features = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
        existing = [col for col in numerical_features if col in df_temp.columns]

        if existing:
            self.scaler.fit(df_temp[existing])

        return self

    def transform(self, df):
        df = df.copy()

        df = self._engineer_features(df)
        df = self._handle_missing_values(df)
        df = self._encode_categorical(df)
        df = self._scale_features(df)

        # Ensure correct columns
        if self.feature_columns is not None:
            for col in self.feature_columns:
                if col not in df.columns:
                    df[col] = 0
            df = df[self.feature_columns]

        # Convert all columns to numeric (fixes object_ type error)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Fill any NaN
        df = df.fillna(0)

        return df

    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

    def _engineer_features(self, df):
        df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
        return df

    def _handle_missing_values(self, df):
        """
        Fill missing values intelligently
        """
        # Age: Use stored medians
        if 'Age' in df.columns:
            for (pclass, sex), median_age in self.age_medians.items():
                mask = (df['Pclass'] == pclass) & (df['Sex'] == sex) & (df['Age'].isnull())
                df.loc[mask, 'Age'] = median_age
            # Fill any remaining with overall median
            overall_median = df['Age'].median()
            if pd.notna(overall_median):
                df['Age'].fillna(overall_median, inplace=True)

        # Fare: Use stored median
        if 'Fare' in df.columns and self.fare_median is not None:
            df['Fare'].fillna(self.fare_median, inplace=True)

        # Embarked: Use stored mode
        if 'Embarked' in df.columns and self.embarked_mode is not None:
            df['Embarked'].fillna(self.embarked_mode, inplace=True)

        return df

    def _encode_categorical(self, df):
        """
        Convert text to numbers using one-hot encoding
        """
        categorical_cols = ['Sex', 'Embarked']
        existing = [col for col in categorical_cols if col in df.columns]

        if existing:
            df = pd.get_dummies(df, columns=existing, drop_first=True, dtype=float)

        return df

    def _scale_features(self, df):
        """
        Scale numerical features to similar ranges
        """
        numerical_features = ['Age', 'Fare', 'SibSp', 'Parch', 'FamilySize']
        existing = [col for col in numerical_features if col in df.columns]

        if existing:
            df[existing] = self.scaler.transform(df[existing])

        return df


def prepare_data(df, preprocessor=None, is_train=True):

    if preprocessor is None:
        preprocessor = TitanicPreprocessor()

    # Separate features and target
    if 'Survived' in df.columns and is_train:
        y = df['Survived'].values
        X_df = df.drop('Survived', axis=1)
    else:
        y = None
        X_df = df.copy()

    # Preprocess
    if is_train:
        X_df = preprocessor.fit_transform(X_df)
    else:
        X_df = preprocessor.transform(X_df)

    # Convert to numpy
    X = X_df.values

    if y is not None:
        return X, y, preprocessor
    else:
        return X, preprocessor