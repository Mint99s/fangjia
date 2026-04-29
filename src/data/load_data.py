import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.impute import SimpleImputer


def load_dataset():
    """
    加载加州房价数据集（波士顿房价数据集已被scikit-learn弃用，推荐使用加州住房数据集）
    """
    housing = fetch_california_housing()
    X = pd.DataFrame(housing.data, columns=housing.feature_names)
    y = pd.Series(housing.target, name='MedHouseVal')
    return X, y


def introduce_missing_values(X, missing_ratio=0.1, random_state=42):
    """
    模拟引入缺失值，用于演示缺失值处理
    """
    np.random.seed(random_state)
    X_missing = X.copy()
    n_samples, n_features = X.shape
    n_missing = int(n_samples * n_features * missing_ratio)
    
    for _ in range(n_missing):
        row = np.random.randint(0, n_samples)
        col = np.random.randint(0, n_features)
        X_missing.iloc[row, col] = np.nan
    
    return X_missing


def handle_missing_values(X, strategy='median'):
    """
    处理缺失值
    strategy: 'mean', 'median', 'most_frequent', 'constant'
    """
    imputer = SimpleImputer(strategy=strategy)
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    return X_imputed


def basic_cleaning(X, y):
    """
    基本数据清洗
    """
    df = pd.concat([X, y], axis=1)
    initial_rows = df.shape[0]
    
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    df = df[~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)]
    
    final_rows = df.shape[0]
    print(f"数据清洗: 移除了 {initial_rows - final_rows} 个离群值样本")
    
    X_clean = df.drop(columns=[y.name])
    y_clean = df[y.name]
    
    return X_clean, y_clean


def get_data_info(X, y):
    """
    获取数据基本信息
    """
    print("=" * 60)
    print("数据基本信息")
    print("=" * 60)
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
    print(f"\n特征名称:")
    for i, col in enumerate(X.columns):
        print(f"  {i+1}. {col}")
    print(f"\n目标变量: {y.name} (房屋中位数价值，单位: 10万美元)")
    print(f"\n缺失值统计:")
    missing = X.isnull().sum()
    if missing.sum() == 0:
        print("  无缺失值")
    else:
        print(missing[missing > 0])
    print("=" * 60)
    
    return {
        'n_features': X.shape[1],
        'n_samples': X.shape[0],
        'features': X.columns.tolist(),
        'target': y.name
    }
