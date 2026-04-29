import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import time


def split_data(X, y, test_size=0.2, random_state=42):
    """
    划分训练集和测试集
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"数据划分: 训练集 {X_train.shape[0]} 样本, 测试集 {X_test.shape[0]} 样本")
    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true, y_pred, model_name):
    """
    计算模型评估指标
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    return {
        'Model': model_name,
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2
    }


def train_linear_regression(X_train, y_train, X_test, y_test):
    """
    训练线性回归模型
    """
    print("\n" + "=" * 60)
    print("训练线性回归模型...")
    print("=" * 60)
    
    start_time = time.time()
    model = LinearRegression()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics_train = calculate_metrics(y_train, y_pred_train, "LinearRegression (Train)")
    metrics_test = calculate_metrics(y_test, y_pred_test, "LinearRegression (Test)")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    print(f"训练时间: {train_time:.4f} 秒")
    print(f"训练集 - MAE: {metrics_train['MAE']:.4f}, RMSE: {metrics_train['RMSE']:.4f}, R²: {metrics_train['R2']:.4f}")
    print(f"测试集 - MAE: {metrics_test['MAE']:.4f}, RMSE: {metrics_test['RMSE']:.4f}, R²: {metrics_test['R2']:.4f}")
    print(f"交叉验证 R² 得分: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    return {
        'model': model,
        'model_name': 'LinearRegression',
        'metrics_train': metrics_train,
        'metrics_test': metrics_test,
        'cv_scores': cv_scores,
        'train_time': train_time,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test
    }


def train_random_forest(X_train, y_train, X_test, y_test, use_grid_search=False):
    """
    训练随机森林模型
    """
    print("\n" + "=" * 60)
    print("训练随机森林模型...")
    print("=" * 60)
    
    start_time = time.time()
    
    if use_grid_search:
        print("使用网格搜索优化超参数...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        rf = RandomForestRegressor(random_state=42, n_jobs=-1)
        grid_search = GridSearchCV(rf, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        print(f"最佳参数: {grid_search.best_params_}")
    else:
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics_train = calculate_metrics(y_train, y_pred_train, "RandomForest (Train)")
    metrics_test = calculate_metrics(y_test, y_pred_test, "RandomForest (Test)")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"训练时间: {train_time:.4f} 秒")
    print(f"训练集 - MAE: {metrics_train['MAE']:.4f}, RMSE: {metrics_train['RMSE']:.4f}, R²: {metrics_train['R2']:.4f}")
    print(f"测试集 - MAE: {metrics_test['MAE']:.4f}, RMSE: {metrics_test['RMSE']:.4f}, R²: {metrics_test['R2']:.4f}")
    print(f"交叉验证 R² 得分: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print(f"\nTop 5 重要特征:")
    print(feature_importance.head(5).to_string(index=False))
    
    return {
        'model': model,
        'model_name': 'RandomForest',
        'metrics_train': metrics_train,
        'metrics_test': metrics_test,
        'cv_scores': cv_scores,
        'train_time': train_time,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'feature_importance': feature_importance
    }


def train_xgboost(X_train, y_train, X_test, y_test, use_grid_search=False):
    """
    训练XGBoost模型
    """
    print("\n" + "=" * 60)
    print("训练XGBoost模型...")
    print("=" * 60)
    
    start_time = time.time()
    
    if use_grid_search:
        print("使用网格搜索优化超参数...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1],
            'subsample': [0.8, 1.0]
        }
        xgb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        grid_search = GridSearchCV(xgb_model, param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=1)
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        print(f"最佳参数: {grid_search.best_params_}")
    else:
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            objective='reg:squarederror',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    metrics_train = calculate_metrics(y_train, y_pred_train, "XGBoost (Train)")
    metrics_test = calculate_metrics(y_test, y_pred_test, "XGBoost (Test)")
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"训练时间: {train_time:.4f} 秒")
    print(f"训练集 - MAE: {metrics_train['MAE']:.4f}, RMSE: {metrics_train['RMSE']:.4f}, R²: {metrics_train['R2']:.4f}")
    print(f"测试集 - MAE: {metrics_test['MAE']:.4f}, RMSE: {metrics_test['RMSE']:.4f}, R²: {metrics_test['R2']:.4f}")
    print(f"交叉验证 R² 得分: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print(f"\nTop 5 重要特征:")
    print(feature_importance.head(5).to_string(index=False))
    
    return {
        'model': model,
        'model_name': 'XGBoost',
        'metrics_train': metrics_train,
        'metrics_test': metrics_test,
        'cv_scores': cv_scores,
        'train_time': train_time,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'feature_importance': feature_importance
    }


def train_all_models(X_train, y_train, X_test, y_test, use_grid_search=False):
    """
    训练所有模型并进行比较
    """
    print("\n" + "=" * 60)
    print("开始训练所有模型...")
    print("=" * 60)
    
    results = {}
    
    results['LinearRegression'] = train_linear_regression(X_train, y_train, X_test, y_test)
    results['RandomForest'] = train_random_forest(X_train, y_train, X_test, y_test, use_grid_search)
    results['XGBoost'] = train_xgboost(X_train, y_train, X_test, y_test, use_grid_search)
    
    comparison_df = pd.DataFrame([
        results['LinearRegression']['metrics_test'],
        results['RandomForest']['metrics_test'],
        results['XGBoost']['metrics_test']
    ])
    
    print("\n" + "=" * 60)
    print("模型测试集性能比较")
    print("=" * 60)
    print(comparison_df.to_string(index=False))
    print("=" * 60)
    
    return results, comparison_df
