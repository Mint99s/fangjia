import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression, RFE
from sklearn.linear_model import LinearRegression


def create_polynomial_features(X, degree=2, interaction_only=True):
    """
    创建多项式特征和交互特征
    """
    poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
    X_poly = poly.fit_transform(X)
    feature_names = poly.get_feature_names_out(X.columns)
    return pd.DataFrame(X_poly, columns=feature_names)


def create_derived_features(X):
    """
    创建派生特征
    """
    X_derived = X.copy()
    
    if 'AveRooms' in X.columns and 'AveBedrms' in X.columns:
        X_derived['BedroomRatio'] = X['AveBedrms'] / (X['AveRooms'] + 1e-6)
    
    if 'AveOccup' in X.columns and 'HouseAge' in X.columns:
        X_derived['OccupancyDensity'] = X['AveOccup'] * X['HouseAge']
    
    if 'MedInc' in X.columns:
        X_derived['MedIncSquared'] = X['MedInc'] ** 2
        X_derived['MedIncLog'] = np.log1p(X['MedInc'])
    
    return X_derived


def scale_features(X, method='standard'):
    """
    特征缩放
    method: 'standard' (StandardScaler) or 'minmax' (MinMaxScaler)
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError("method must be 'standard' or 'minmax'")
    
    X_scaled = scaler.fit_transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns), scaler


def select_features(X, y, method='kbest', k=10):
    """
    特征选择
    method: 'kbest' (SelectKBest), 'rfe' (Recursive Feature Elimination)
    """
    if method == 'kbest':
        selector = SelectKBest(score_func=f_regression, k=k)
        X_selected = selector.fit_transform(X, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        
    elif method == 'rfe':
        estimator = LinearRegression()
        selector = RFE(estimator, n_features_to_select=k)
        X_selected = selector.fit_transform(X, y)
        selected_indices = selector.get_support(indices=True)
        selected_features = X.columns[selected_indices].tolist()
        
    else:
        raise ValueError("method must be 'kbest' or 'rfe'")
    
    return pd.DataFrame(X_selected, columns=selected_features), selected_features


def perform_feature_engineering(X, y, config=None):
    """
    执行完整的特征工程流程
    """
    if config is None:
        config = {
            'create_poly': True,
            'create_derived': True,
            'poly_degree': 2,
            'scale_method': 'standard',
            'select_features': False,
            'k_features': 15
        }
    
    print("=" * 60)
    print("开始特征工程...")
    print("=" * 60)
    print(f"原始特征数量: {X.shape[1]}")
    
    X_processed = X.copy()
    
    if config.get('create_derived', False):
        X_processed = create_derived_features(X_processed)
        print(f"创建派生特征后: {X_processed.shape[1]} 个特征")
    
    if config.get('create_poly', False):
        X_processed = create_polynomial_features(
            X_processed, 
            degree=config.get('poly_degree', 2),
            interaction_only=True
        )
        print(f"创建多项式特征后: {X_processed.shape[1]} 个特征")
    
    scaler = None
    if config.get('scale_method'):
        X_processed, scaler = scale_features(X_processed, method=config['scale_method'])
        print(f"特征缩放完成 ({config['scale_method']}缩放)")
    
    selected_features = None
    if config.get('select_features', False):
        k = min(config.get('k_features', 15), X_processed.shape[1])
        X_processed, selected_features = select_features(
            X_processed, y, 
            method='kbest', 
            k=k
        )
        print(f"特征选择后: {X_processed.shape[1]} 个特征")
        print(f"选择的特征: {selected_features}")
    
    print("=" * 60)
    
    return {
        'X': X_processed,
        'scaler': scaler,
        'selected_features': selected_features,
        'feature_count': X_processed.shape[1]
    }
