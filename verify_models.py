"""
验证模型训练和配置结果
"""

import os
import sys
import logging
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent / 'PyCharmMiscProject'))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_model_files():
    """检查模型文件是否存在"""
    print("=" * 80)
    print("检查模型文件")
    print("=" * 80)
    
    # 检查学习排序模型
    ltr_model = Path(__file__).parent / 'models' / 'ltr_model_lightgbm.pkl'
    print(f"学习排序模型: {ltr_model}")
    print(f"  存在: {ltr_model.exists()}")
    if ltr_model.exists():
        size = ltr_model.stat().st_size / 1024
        print(f"  大小: {size:.2f} KB")
    print()
    
    # 检查路径优化器模型
    rl_model = Path(__file__).parent / 'models' / 'rl_path_optimizer.pth'
    print(f"路径优化器模型: {rl_model}")
    print(f"  存在: {rl_model.exists()}")
    if rl_model.exists():
        size = rl_model.stat().st_size / 1024
        print(f"  大小: {size:.2f} KB")
    print()


def check_local_model_config():
    """检查本地模型配置"""
    print("=" * 80)
    print("检查本地模型配置")
    print("=" * 80)
    
    # 检查实体链接器配置
    linker_file = Path(__file__).parent / 'PyCharmMiscProject' / 'core' / 'knowledge' / 'entity_linking' / 'semantic_entity_linker.py'
    
    if linker_file.exists():
        with open(linker_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否使用本地模型路径
        if 'model_cache' in content:
            print("✓ 实体链接器已配置为使用本地模型")
        else:
            print("✗ 实体链接器仍使用远程模型")
    else:
        print("✗ 实体链接器配置文件不存在")
    print()


def test_learning_to_rank():
    """测试学习排序模型"""
    print("=" * 80)
    print("测试学习排序模型")
    print("=" * 80)
    
    try:
        from core.retrieval.learning_to_rank import LearningToRankManager
        import numpy as np
        
        # 初始化学习排序管理器
        ltr_manager = LearningToRankManager(
            model_path="./models",
            model_type="lightgbm"
        )
        
        # 检查模型是否加载
        if ltr_manager.model is not None:
            print("✓ 学习排序模型加载成功")
            
            # 测试特征提取
            test_query = "什么是主键"
            test_doc = "主键是表中唯一标识每一行的列或列组合"
            test_metadata = {
                'similarity': 0.85,
                'metadata_relevance': 0.7,
                'keyword_match_score': 0.9,
                'content_relevance': 0.8,
                'document_quality': 0.75,
                'query_type': 'concept',
                'keywords': ['主键', '唯一标识']
            }
            
            features = ltr_manager.extract_features(
                test_query, test_doc, test_metadata, 'database_concepts'
            )
            
            print(f"✓ 特征提取成功，提取了 {len(features)} 个特征")
            print(f"  特征向量: {features[:5]}...")
            
            # 测试预测
            X = np.array([features])
            predictions = ltr_manager.predict(X)
            print(f"✓ 预测成功，分数: {predictions[0]:.4f}")
            
            # 获取特征重要性
            importance = ltr_manager.get_feature_importance()
            if importance:
                print("\n特征重要性:")
                for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]:
                    print(f"  {feat}: {imp:.4f}")
        else:
            print("✗ 学习排序模型未加载")
            
    except Exception as e:
        print(f"✗ 测试学习排序模型失败: {e}")
        import traceback
        traceback.print_exc()
    print()


def test_entity_linker():
    """测试实体链接器（使用本地模型）"""
    print("=" * 80)
    print("测试实体链接器")
    print("=" * 80)
    
    try:
        from core.knowledge.entity_linking.semantic_entity_linker import (
            SemanticEntityLinker, EntityLinkingConfig
        )
        from sentence_transformers import SentenceTransformer
        
        # 使用本地模型路径
        local_model_path = str(Path(__file__).parent / 'model_cache' / 'models--BAAI--bge-m3' / 'snapshots' / '5617a9f61b028005a4858fdac845db406aefb181')
        
        # 测试本地模型加载
        print(f"加载本地模型: {local_model_path}")
        model = SentenceTransformer(local_model_path, device='cpu')
        print("✓ 本地模型加载成功")
        
        # 测试嵌入生成
        test_text = ["主键", "外键", "索引"]
        embeddings = model.encode(test_text)
        print(f"✓ 嵌入生成成功，形状: {embeddings.shape}")
        
        # 测试实体链接器初始化
        config = EntityLinkingConfig(
            embedding_model=local_model_path,
            device='cpu'
        )
        
        linker = SemanticEntityLinker(config)
        print("✓ 实体链接器初始化成功")
        
    except Exception as e:
        print(f"✗ 测试实体链接器失败: {e}")
        import traceback
        traceback.print_exc()
    print()


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("模型训练和配置验证")
    print("=" * 80)
    print()
    
    # 检查模型文件
    check_model_files()
    
    # 检查本地模型配置
    check_local_model_config()
    
    # 测试学习排序模型
    test_learning_to_rank()
    
    # 测试实体链接器
    test_entity_linker()
    
    print("=" * 80)
    print("验证完成")
    print("=" * 80)


if __name__ == "__main__":
    main()
