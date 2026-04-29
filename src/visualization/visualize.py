import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


sns.set_style("whitegrid")


def plot_correlation_heatmap(X, y, save_path=None):
    """
    Plot correlation heatmap
    """
    print("\nGenerating correlation heatmap...")
    
    df = pd.concat([X, y], axis=1)
    corr = df.corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, 
        mask=mask,
        annot=True, 
        cmap='RdBu_r', 
        center=0,
        square=True, 
        linewidths=0.5,
        fmt='.2f',
        cbar_kws={'shrink': 0.8}
    )
    plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_feature_distributions(X, save_path=None):
    """
    Plot feature distributions
    """
    print("Generating feature distributions...")
    
    n_features = X.shape[1]
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    
    for i, col in enumerate(X.columns):
        sns.histplot(X[col], kde=True, ax=axes[i], bins=30, color='skyblue', edgecolor='black')
        axes[i].set_title(f'{col} Distribution', fontsize=12)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('Frequency')
        
        skewness = X[col].skew()
        axes[i].text(0.95, 0.95, f'Skewness: {skewness:.2f}', 
                    transform=axes[i].transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Feature Distribution Histograms', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature distributions saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_target_distribution(y, save_path=None):
    """
    Plot target variable distribution
    """
    print("Generating target distribution...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.histplot(y, kde=True, ax=ax1, bins=30, color='coral', edgecolor='black')
    ax1.set_title('House Price Distribution (Original)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Median House Value (100K USD)')
    ax1.set_ylabel('Frequency')
    
    y_log = np.log1p(y)
    sns.histplot(y_log, kde=True, ax=ax2, bins=30, color='seagreen', edgecolor='black')
    ax2.set_title('House Price Distribution (Log Transformed)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('log(Median House Value + 1)')
    ax2.set_ylabel('Frequency')
    
    plt.suptitle('Target Variable Distribution Analysis', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Target distribution saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_model_comparison(comparison_df, save_path=None):
    """
    Plot model comparison
    """
    print("Generating model comparison...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = ['MAE', 'RMSE', 'R2']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    titles = [
        'MAE Comparison (Lower is Better)', 
        'RMSE Comparison (Lower is Better)', 
        'R² Comparison (Higher is Better)'
    ]
    
    for i, (metric, color, title) in enumerate(zip(metrics, colors, titles)):
        bars = axes[i].bar(comparison_df['Model'], comparison_df[metric], color=color, edgecolor='black', alpha=0.8)
        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].set_ylabel(metric)
        axes[i].set_xlabel('Model')
        axes[i].tick_params(axis='x', rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('Model Performance Metrics Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_predictions_vs_actual(y_test, predictions, model_names, save_path=None):
    """
    Plot predictions vs actual values
    """
    print("Generating predictions vs actual...")
    
    n_models = len(model_names)
    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6 * n_rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, (model_name, y_pred) in enumerate(zip(model_names, predictions)):
        ax = axes[i]
        
        ax.scatter(y_test, y_pred, alpha=0.5, edgecolors='none', s=20)
        
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual Values', fontsize=11)
        ax.set_ylabel('Predicted Values', fontsize=11)
        ax.set_title(f'{model_name}\nPredictions vs Actual Values', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left')
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.grid(True, alpha=0.3)
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Model Predictions vs Actual Values Comparison', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Predictions vs actual saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_residuals(y_test, predictions, model_names, save_path=None):
    """
    Plot residual analysis
    """
    print("Generating residual analysis...")
    
    n_models = len(model_names)
    n_cols = 2
    n_rows = (n_models + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 6 * n_rows))
    if n_models == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    for i, (model_name, y_pred) in enumerate(zip(model_names, predictions)):
        ax = axes[i]
        residuals = y_test - y_pred
        
        ax.scatter(y_pred, residuals, alpha=0.5, edgecolors='none', s=20)
        ax.axhline(y=0, color='r', linestyle='--', lw=2)
        
        ax.set_xlabel('Predicted Values', fontsize=11)
        ax.set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
        ax.set_title(f'{model_name}\nResidual Analysis', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        mean_res = residuals.mean()
        std_res = residuals.std()
        ax.text(0.02, 0.98, 
                f'Mean: {mean_res:.4f}\nStd: {std_res:.4f}',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('Model Residual Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Residual analysis saved to: {save_path}")
    
    plt.close()
    return save_path


def plot_feature_importance(feature_importance, model_name, top_n=15, save_path=None):
    """
    Plot feature importance
    """
    print(f"Generating {model_name} feature importance...")
    
    if len(feature_importance) > top_n:
        feature_importance = feature_importance.head(top_n)
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance)))
    
    bars = plt.barh(
        range(len(feature_importance)),
        feature_importance['importance'],
        color=colors,
        edgecolor='black'
    )
    
    plt.yticks(range(len(feature_importance)), feature_importance['feature'])
    plt.gca().invert_yaxis()
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.title(f'{model_name} - Feature Importance (Top {top_n})', fontsize=14, fontweight='bold')
    
    for i, (bar, imp) in enumerate(zip(bars, feature_importance['importance'])):
        plt.text(imp, bar.get_y() + bar.get_height()/2,
                f'{imp:.4f}', va='center', ha='left', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance saved to: {save_path}")
    
    plt.close()
    return save_path
