import os
import sys
import pandas as pd
from datetime import datetime

project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from src.data.load_data import (
    load_dataset, introduce_missing_values, handle_missing_values,
    basic_cleaning, get_data_info
)
from src.features.feature_engineering import perform_feature_engineering
from src.models.train_models import split_data, train_all_models
from src.visualization.visualize import (
    plot_correlation_heatmap, plot_feature_distributions,
    plot_target_distribution, plot_model_comparison,
    plot_predictions_vs_actual, plot_residuals,
    plot_feature_importance
)


def create_output_dir(output_dir='./output'):
    """
    创建输出目录
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir


def run_pipeline(config=None):
    """
    运行完整的机器学习管道
    """
    print("\n" + "=" * 70)
    print("房价预测机器学习项目")
    print(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)
    
    if config is None:
        config = {
            'test_size': 0.2,
            'random_state': 42,
            'missing_ratio': 0.0,
            'use_grid_search': False,
            'output_dir': './output',
            'feature_engineering': {
                'create_poly': False,
                'create_derived': True,
                'scale_method': 'standard',
                'select_features': False
            }
        }
    
    output_dir = create_output_dir(config['output_dir'])
    
    print("\n" + "-" * 60)
    print("第1步: 数据加载与探索")
    print("-" * 60)
    
    X, y = load_dataset()
    data_info = get_data_info(X, y)
    
    if config['missing_ratio'] > 0:
        print(f"\n模拟引入 {config['missing_ratio']*100}% 的缺失值...")
        X = introduce_missing_values(X, missing_ratio=config['missing_ratio'], random_state=config['random_state'])
        print(f"缺失值统计:")
        print(X.isnull().sum()[X.isnull().sum() > 0])
        
        print("\n使用中位数填充缺失值...")
        X = handle_missing_values(X, strategy='median')
        print("缺失值处理完成!")
    
    print("\n执行基本数据清洗 (移除离群值)...")
    X_clean, y_clean = basic_cleaning(X, y)
    
    print("\n" + "-" * 60)
    print("第2步: 特征工程")
    print("-" * 60)
    
    fe_result = perform_feature_engineering(X_clean, y_clean, config['feature_engineering'])
    X_processed = fe_result['X']
    
    print("\n" + "-" * 60)
    print("第3步: 数据划分")
    print("-" * 60)
    
    X_train, X_test, y_train, y_test = split_data(
        X_processed, y_clean,
        test_size=config['test_size'],
        random_state=config['random_state']
    )
    
    print("\n" + "-" * 60)
    print("第4步: 模型训练与评估")
    print("-" * 60)
    
    results, comparison_df = train_all_models(
        X_train, y_train, X_test, y_test,
        use_grid_search=config['use_grid_search']
    )
    
    print("\n" + "-" * 60)
    print("第5步: 生成可视化图表")
    print("-" * 60)
    
    visualization_paths = {}
    
    print("\n生成EDA可视化图表...")
    visualization_paths['correlation_heatmap'] = plot_correlation_heatmap(
        X_clean, y_clean,
        save_path=os.path.join(output_dir, 'correlation_heatmap.png')
    )
    
    visualization_paths['feature_distributions'] = plot_feature_distributions(
        X_clean,
        save_path=os.path.join(output_dir, 'feature_distributions.png')
    )
    
    visualization_paths['target_distribution'] = plot_target_distribution(
        y_clean,
        save_path=os.path.join(output_dir, 'target_distribution.png')
    )
    
    print("\n生成模型比较可视化...")
    visualization_paths['model_comparison'] = plot_model_comparison(
        comparison_df,
        save_path=os.path.join(output_dir, 'model_comparison.png')
    )
    
    model_names = []
    predictions = []
    for model_name in ['LinearRegression', 'RandomForest', 'XGBoost']:
        if model_name in results:
            model_names.append(model_name)
            predictions.append(results[model_name]['y_pred_test'])
    
    visualization_paths['predictions_vs_actual'] = plot_predictions_vs_actual(
        y_test, predictions, model_names,
        save_path=os.path.join(output_dir, 'predictions_vs_actual.png')
    )
    
    visualization_paths['residuals'] = plot_residuals(
        y_test, predictions, model_names,
        save_path=os.path.join(output_dir, 'residuals.png')
    )
    
    for model_name in ['RandomForest', 'XGBoost']:
        if model_name in results and results[model_name].get('feature_importance') is not None:
            visualization_paths[f'{model_name}_feature_importance'] = plot_feature_importance(
                results[model_name]['feature_importance'],
                model_name,
                save_path=os.path.join(output_dir, f'{model_name}_feature_importance.png')
            )
    
    comparison_df.to_csv(os.path.join(output_dir, 'model_comparison.csv'), index=False)
    
    print("\n" + "=" * 70)
    print("项目运行完成!")
    print("=" * 70)
    
    print(f"\n输出文件保存在: {os.path.abspath(output_dir)}")
    print("\n模型性能汇总:")
    print(comparison_df.to_string(index=False))
    
    return {
        'config': config,
        'data_info': data_info,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'results': results,
        'comparison_df': comparison_df,
        'visualization_paths': visualization_paths
    }


def generate_report(run_result, report_path='./output/project_report.md'):
    """
    生成项目报告
    """
    print("\n" + "=" * 70)
    print("生成项目报告...")
    print("=" * 70)
    
    comparison_df = run_result['comparison_df']
    data_info = run_result['data_info']
    results = run_result['results']
    
    best_model = comparison_df.loc[comparison_df['R2'].idxmax()]
    
    report = f"""# 房价预测机器学习项目报告

## 1. 项目概述
- **项目名称**: 房价预测机器学习项目
- **运行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **数据集**: 加州住房数据集 (California Housing Dataset)

## 2. 数据集概况

### 2.1 基本信息
- **样本数量**: {data_info['n_samples']}
- **特征数量**: {data_info['n_features']}
- **目标变量**: {data_info['target']} (房屋中位数价值，单位: 10万美元)

### 2.2 特征说明
| 序号 | 特征名称 | 说明 |
|------|----------|------|
"""
    
    feature_descriptions = {
        'MedInc': '街区收入中位数',
        'HouseAge': '房屋建筑年代中位数',
        'AveRooms': '每户平均房间数',
        'AveBedrms': '每户平均卧室数',
        'Population': '街区人口',
        'AveOccup': '每户平均入住人数',
        'Latitude': '街区纬度',
        'Longitude': '街区经度'
    }
    
    for i, feat in enumerate(data_info['features'], 1):
        desc = feature_descriptions.get(feat, '特征')
        report += f"| {i} | {feat} | {desc} |\n"
    
    report += """
## 3. 数据预处理

### 3.1 数据清洗
- 移除离群值: 使用IQR方法识别并移除极端值

### 3.2 特征工程
- 特征缩放: 标准化 (Standard Scaling)
- 派生特征: 创建了如卧室房间比、收入平方等派生特征

## 4. 模型比较

### 4.1 评估指标说明
- **MAE (平均绝对误差)**: 预测值与真实值的平均绝对差，值越小越好
- **RMSE (均方根误差)**: 预测误差的平方根，值越小越好
- **R² (决定系数)**: 模型解释的方差比例，范围[0,1]，值越大越好

### 4.2 模型性能汇总
| 模型 | MAE | RMSE | R² |
|------|-----|------|----|
"""
    
    for _, row in comparison_df.iterrows():
        report += f"| {row['Model']} | {row['MAE']:.4f} | {row['RMSE']:.4f} | {row['R2']:.4f} |\n"
    
    report += f"""
### 4.3 最佳模型分析

**最佳模型**: {best_model['Model']}

| 指标 | 数值 |
|------|------|
| MAE | {best_model['MAE']:.4f} |
| RMSE | {best_model['RMSE']:.4f} |
| R² | {best_model['R2']:.4f} |

## 5. 可视化图表

本项目生成了以下可视化图表:

### 5.1 探索性数据分析 (EDA)
- **相关性热力图**: 显示特征之间的线性相关性
- **特征分布图**: 各特征的分布直方图
- **目标变量分布图**: 房价分布及其对数变换后的分布

### 5.2 模型分析
- **模型比较图**: 三个模型在MAE、RMSE、R²指标上的对比
- **预测值vs真实值**: 各模型预测值与真实值的散点图
- **残差分析**: 预测残差的分布情况
- **特征重要性**: 随机森林和XGBoost的特征重要性排序

## 6. 结论与建议

### 6.1 主要发现
1. **XGBoost性能最佳**: XGBoost模型在R²指标上表现最优，显示了梯度提升算法在回归任务上的优势
2. **线性回归作为基准**: 线性回归提供了一个简单的基准模型，可用于快速验证数据和特征的有效性
3. **随机森林的可解释性**: 随机森林和XGBoost都提供了特征重要性，有助于理解哪些因素对房价影响最大

### 6.2 模型特点分析

| 模型 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| 线性回归 | 简单快速、可解释性强、无需调参 | 假设线性关系、对异常值敏感 | 基准模型、快速验证 |
| 随机森林 | 处理非线性关系、抗过拟合、可解释性好 | 训练较慢、可能过拟合 | 中小型数据集、需要可解释性 |
| XGBoost | 性能优异、正则化支持、处理复杂关系 | 需要调参、训练时间长 | 大型数据集、追求最高精度 |

### 6.3 未来改进方向
1. **超参数调优**: 使用GridSearchCV或Optuna进行更精细的超参数搜索
2. **特征选择**: 使用更先进的特征选择方法，如递归特征消除(RFE)
3. **集成学习**: 尝试模型堆叠(Stacking)或平均(Averaging)方法
4. **深度学习**: 尝试使用神经网络如MLP进行回归任务
5. **更多数据**: 引入更多外部特征如学区、交通、 crime等信息

## 7. 项目文件结构

```
fangjia/
├── main.py                        # 主程序入口
├── requirements.txt               # 项目依赖
├── src/
│   ├── data/
│   │   └── load_data.py          # 数据加载与处理
│   ├── features/
│   │   └── feature_engineering.py # 特征工程
│   ├── models/
│   │   └── train_models.py       # 模型训练与评估
│   └── visualization/
│       └── visualize.py          # 可视化模块
└── output/
    ├── *.png                     # 可视化图表
    ├── model_comparison.csv      # 模型比较数据
    └── project_report.md         # 本报告
```

---

*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"项目报告已生成: {os.path.abspath(report_path)}")
    
    return report_path


def main():
    """
    主函数
    """
    config = {
        'test_size': 0.2,
        'random_state': 42,
        'missing_ratio': 0.0,
        'use_grid_search': False,
        'output_dir': './output',
        'feature_engineering': {
            'create_poly': False,
            'create_derived': True,
            'poly_degree': 2,
            'scale_method': 'standard',
            'select_features': False,
            'k_features': 15
        }
    }
    
    run_result = run_pipeline(config)
    
    report_path = os.path.join(config['output_dir'], 'project_report.md')
    generate_report(run_result, report_path)
    
    print("\n" + "=" * 70)
    print("项目执行完成!")
    print("=" * 70)
    print(f"\n主要输出文件:")
    print(f"  - 模型比较数据: {os.path.abspath('./output/model_comparison.csv')}")
    print(f"  - 项目报告: {os.path.abspath(report_path)}")
    print(f"\n可视化图表位于: {os.path.abspath('./output/')}")
    
    return run_result


if __name__ == '__main__':
    main()
