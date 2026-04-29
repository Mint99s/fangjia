import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")


def plot_correlation_heatmap(X, y, save_path=None):
    """
    绘制特征相关性热力图
    """
    print("\n生成相关性热力图...")
    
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
    plt.title('特征相关性热力图', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热力图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_feature_distributions(X, save_path=None):
    """
    绘制特征分布直方图
    """
    print("生成特征分布图...")
    
    n_features = X.shape[1]
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    
    for i, col in enumerate(X.columns):
        sns.histplot(X[col], kde=True, ax=axes[i], bins=30, color='skyblue', edgecolor='black')
        axes[i].set_title(f'{col} 分布', fontsize=12)
        axes[i].set_xlabel('')
        axes[i].set_ylabel('频数')
        
        skewness = X[col].skew()
        axes[i].text(0.95, 0.95, f'偏度: {skewness:.2f}', 
                    transform=axes[i].transAxes, ha='right', va='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('特征分布直方图', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征分布图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_target_distribution(y, save_path=None):
    """
    绘制目标变量分布
    """
    print("生成目标变量分布图...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.histplot(y, kde=True, ax=ax1, bins=30, color='coral', edgecolor='black')
    ax1.set_title('房屋价格分布 (原始)', fontsize=12, fontweight='bold')
    ax1.set_xlabel('房屋中位数价值 (10万美元)')
    ax1.set_ylabel('频数')
    
    y_log = np.log1p(y)
    sns.histplot(y_log, kde=True, ax=ax2, bins=30, color='seagreen', edgecolor='black')
    ax2.set_title('房屋价格分布 (对数变换)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('log(房屋中位数价值 + 1)')
    ax2.set_ylabel('频数')
    
    plt.suptitle('目标变量分布分析', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"目标变量分布图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_model_comparison(comparison_df, save_path=None):
    """
    绘制模型比较图
    """
    print("生成模型比较图...")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    metrics = ['MAE', 'RMSE', 'R2']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    titles = ['MAE 比较 (越小越好)', 'RMSE 比较 (越小越好)', 'R² 比较 (越大越好)']
    
    for i, (metric, color, title) in enumerate(zip(metrics, colors, titles)):
        bars = axes[i].bar(comparison_df['Model'], comparison_df[metric], color=color, edgecolor='black', alpha=0.8)
        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].set_ylabel(metric)
        axes[i].set_xlabel('模型')
        axes[i].tick_params(axis='x', rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.suptitle('模型性能指标比较', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"模型比较图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_predictions_vs_actual(y_test, predictions, model_names, save_path=None):
    """
    绘制预测值与真实值对比图
    """
    print("生成预测值与真实值对比图...")
    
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
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测线')
        
        ax.set_xlabel('真实值', fontsize=11)
        ax.set_ylabel('预测值', fontsize=11)
        ax.set_title(f'{model_name}\n预测值 vs 真实值', fontsize=12, fontweight='bold')
        ax.legend(loc='upper left')
        ax.set_xlim(min_val, max_val)
        ax.set_ylim(min_val, max_val)
        ax.grid(True, alpha=0.3)
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('模型预测值与真实值对比', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"预测对比图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_residuals(y_test, predictions, model_names, save_path=None):
    """
    绘制残差图
    """
    print("生成残差分析图...")
    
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
        
        ax.set_xlabel('预测值', fontsize=11)
        ax.set_ylabel('残差 (真实值 - 预测值)', fontsize=11)
        ax.set_title(f'{model_name}\n残差分析', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        mean_res = residuals.mean()
        std_res = residuals.std()
        ax.text(0.02, 0.98, 
                f'均值: {mean_res:.4f}\n标准差: {std_res:.4f}',
                transform=ax.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.suptitle('模型残差分析', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"残差图已保存至: {save_path}")
    
    plt.close()
    return save_path


def plot_feature_importance(feature_importance, model_name, top_n=15, save_path=None):
    """
    绘制特征重要性图
    """
    print(f"生成 {model_name} 特征重要性图...")
    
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
    plt.xlabel('重要性', fontsize=12)
    plt.ylabel('特征', fontsize=12)
    plt.title(f'{model_name} - 特征重要性 (Top {top_n})', fontsize=14, fontweight='bold')
    
    for i, (bar, imp) in enumerate(zip(bars, feature_importance['importance'])):
        plt.text(imp, bar.get_y() + bar.get_height()/2,
                f'{imp:.4f}', va='center', ha='left', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征重要性图已保存至: {save_path}")
    
    plt.close()
    return save_path


def generate_all_visualizations(X, y, results, comparison_df, output_dir='./output'):
    """
    生成所有可视化图表
    """
    import os
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("\n" + "=" * 60)
    print("开始生成可视化图表...")
    print("=" * 60)
    
    visualization_paths = {}
    
    visualization_paths['correlation_heatmap'] = plot_correlation_heatmap(
        X, y, 
        save_path=os.path.join(output_dir, 'correlation_heatmap.png')
    )
    
    visualization_paths['feature_distributions'] = plot_feature_distributions(
        X, 
        save_path=os.path.join(output_dir, 'feature_distributions.png')
    )
    
    visualization_paths['target_distribution'] = plot_target_distribution(
        y, 
        save_path=os.path.join(output_dir, 'target_distribution.png')
    )
    
    visualization_paths['model_comparison'] = plot_model_comparison(
        comparison_df, 
        save_path=os.path.join(output_dir, 'model_comparison.png')
    )
    
    model_names = []
    predictions = []
    for model_name, result in results.items():
        model_names.append(model_name)
        predictions.append(result['y_pred_test'])
    
    visualization_paths['predictions_vs_actual'] = plot_predictions_vs_actual(
        results['LinearRegression']['y_pred_test'].shape[0] > 0 and results['LinearRegression']['y_pred_test'] is not None,
        predictions, 
        model_names,
        save_path=os.path.join(output_dir, 'predictions_vs_actual.png')
    )
    
    y_test = results['LinearRegression']['y_pred_test'].shape[0] > 0 and results['LinearRegression']['y_pred_test'] is not None
    visualization_paths['residuals'] = plot_residuals(
        results['LinearRegression']['y_pred_test'].shape[0] > 0 and results['LinearRegression']['y_pred_test'] is not None,
        predictions, 
        model_names,
        save_path=os.path.join(output_dir, 'residuals.png')
    )
    
    for model_name in ['RandomForest', 'XGBoost']:
        if results.get(model_name) and results[model_name].get('feature_importance') is not None:
            visualization_paths[f'{model_name}_feature_importance'] = plot_feature_importance(
                results[model_name]['feature_importance'],
                model_name,
                save_path=os.path.join(output_dir, f'{model_name}_feature_importance.png')
            )
    
    print("\n" + "=" * 60)
    print("可视化图表生成完成!")
    print("=" * 60)
    
    return visualization_paths
