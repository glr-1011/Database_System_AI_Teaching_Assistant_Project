"""
单独训练学习排序模型
"""

import os
import sys
import logging
from pathlib import Path
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent / 'PyCharmMiscProject'))

# 配置日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def train_ltr_only():
    """只训练学习排序模型"""
    from core.retrieval.learning_to_rank import LearningToRankManager
    
    # 初始化学习排序管理器
    ltr_manager = LearningToRankManager(
        model_path="./models",
        model_type="lightgbm"
    )
    
    # 生成模拟训练数据
    print("生成模拟训练数据...")
    np.random.seed(42)
    
    num_samples = 1000
    num_features = 15
    
    # 生成特征矩阵
    X = np.random.rand(num_samples, num_features)
    
    # 生成标签（排序分数）
    y = 0.3 * X[:, 0] + 0.2 * X[:, 1] + 0.15 * X[:, 2] + 0.1 * X[:, 3] + np.random.randn(num_samples) * 0.1
    y = (y - y.min()) / (y.max() - y.min())  # 归一化到[0,1]
    
    print(f"训练数据: {num_samples} 样本, {num_features} 特征")
    print(f"特征范围: [{X.min():.3f}, {X.max():.3f}]")
    print(f"标签范围: [{y.min():.3f}, {y.max():.3f}]")
    
    # 为排序任务创建group（每个查询的文档数量）
    # 这里简单模拟100个查询，每个查询10个文档
    group = [10] * 100  # 100个查询，每个查询10个文档
    print(f"Group: {group[:10]}... (共{len(group)}个)")
    print(f"Group总和: {sum(group)}")
    print(f"样本数: {len(X)}")
    
    # 训练模型
    print("\n开始训练...")
    try:
        success = ltr_manager.train(X, y)
        
        if success:
            print("✓ 学习排序模型训练完成")
            
            # 获取特征重要性
            importance = ltr_manager.get_feature_importance()
            if importance:
                print("\n特征重要性:")
                for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]:
                    print(f"  {feat}: {imp:.4f}")
            
            # 测试预测
            print("\n测试预测...")
            test_X = X[:5]
            predictions = ltr_manager.predict(test_X)
            print(f"前5个样本的预测分数: {predictions}")
            
            # 检查模型文件是否生成
            import os
            model_file = os.path.join("./models", f"ltr_model_{ltr_manager.model_type}.pkl")
            if os.path.exists(model_file):
                print(f"\n✓ 模型文件已保存: {model_file}")
                print(f"  文件大小: {os.path.getsize(model_file) / 1024:.2f} KB")
            
            return True
        else:
            print("✗ 学习排序模型训练失败")
            return False
    except Exception as e:
        print(f"✗ 训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("=" * 80)
    print("单独训练学习排序模型")
    print("=" * 80)
    
    result = train_ltr_only()
    
    print("\n" + "=" * 80)
    print(f"训练结果: {'成功' if result else '失败'}")
    print("=" * 80)
