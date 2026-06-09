"""
修改配置使用本地模型并训练学习排序和路径优化器

1. 修改实体链接器使用本地模型
2. 训练学习排序模型
3. 训练路径优化器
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

# 设置本地模型路径
MODEL_CACHE_DIR = Path(__file__).parent / 'model_cache'
# 正确的模型路径（使用HF格式的快照目录）
LOCAL_BGE_M3 = str(MODEL_CACHE_DIR / 'models--BAAI--bge-m3' / 'snapshots' / '5617a9f61b028005a4858fdac845db406aefb181')
LOCAL_BGE_LARGE_ZH = str(MODEL_CACHE_DIR / 'BAAI_bge-large-zh')
LOCAL_BGE_M3_OLD = str(MODEL_CACHE_DIR / 'BAAI_bge-m3')

print("=" * 80)
print("本地模型路径配置")
print("=" * 80)
print(f"MODEL_CACHE_DIR: {MODEL_CACHE_DIR}")
print(f"LOCAL_BGE_M3 (HF格式): {LOCAL_BGE_M3}")
print(f"LOCAL_BGE_M3 (ST格式): {LOCAL_BGE_M3_OLD}")
print(f"LOCAL_BGE_LARGE_ZH: {LOCAL_BGE_LARGE_ZH}")
print()

# 检查模型是否存在
print("检查本地模型:")
print(f"  BAAI_bge-m3 (HF格式): {Path(LOCAL_BGE_M3).exists()}")
print(f"  BAAI_bge-m3 (ST格式): {Path(LOCAL_BGE_M3_OLD).exists()}")
print(f"  BAAI_bge-large-zh: {Path(LOCAL_BGE_LARGE_ZH).exists()}")
print()

# 检查HF格式模型文件
if Path(LOCAL_BGE_M3).exists():
    model_files = list(Path(LOCAL_BGE_M3).iterdir())
    print("BAAI_bge-m3 (HF格式)文件:")
    for f in model_files[:10]:
        print(f"  - {f.name}")
    if len(model_files) > 10:
        print(f"  ... 还有 {len(model_files) - 10} 个文件")
print()


def patch_entity_linker():
    """修改实体链接器使用本地模型"""
    print("=" * 80)
    print("修改实体链接器配置")
    print("=" * 80)
    
    # 读取原始文件
    linker_file = Path(__file__).parent / 'PyCharmMiscProject' / 'core' / 'knowledge' / 'entity_linking' / 'semantic_entity_linker.py'
    
    with open(linker_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修改默认模型路径
    old_config = 'embedding_model: str = "BAAI/bge-m3"'
    new_config = f'embedding_model: str = r"{LOCAL_BGE_M3}"'
    
    if old_config in content:
        content = content.replace(old_config, new_config)
        print(f"✓ 修改默认嵌入模型路径为本地路径")
    else:
        print(f"! 未找到默认配置，可能已经修改过")
    
    # 保存修改后的文件
    with open(linker_file, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"✓ 实体链接器配置已更新")
    print()


def train_learning_to_rank():
    """训练学习排序模型"""
    print("=" * 80)
    print("训练学习排序模型")
    print("=" * 80)
    
    from core.retrieval.learning_to_rank import LearningToRankManager
    import numpy as np
    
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
    y = np.random.rand(num_samples)
    
    # 添加一些相关性
    y = 0.3 * X[:, 0] + 0.2 * X[:, 1] + 0.15 * X[:, 2] + 0.1 * X[:, 3] + np.random.randn(num_samples) * 0.1
    y = (y - y.min()) / (y.max() - y.min())  # 归一化到[0,1]
    
    print(f"训练数据: {num_samples} 样本, {num_features} 特征")
    print(f"特征范围: [{X.min():.3f}, {X.max():.3f}]")
    print(f"标签范围: [{y.min():.3f}, {y.max():.3f}]")
    
    # 训练模型
    print("\n开始训练...")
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
        
        return True
    else:
        print("✗ 学习排序模型训练失败")
        return False


def train_path_optimizer():
    """训练路径优化器"""
    print("\n" + "=" * 80)
    print("训练路径优化器")
    print("=" * 80)
    
    try:
        from core.knowledge.entity_linking.enhanced_entity_linker import (
            EnhancedEntityLinker, EntityLinkingConfig
        )
        from core.knowledge.entity_linking.semantic_entity_linker import EntityLinkingConfig as STConfig
        
        # 使用本地模型配置
        config = EntityLinkingConfig(
            embedding_model=LOCAL_BGE_M3,
            device='cpu'
        )
        
        # 初始化实体链接器
        # 传递本地模型给EntityDisambiguator
        from sentence_transformers import SentenceTransformer
        local_embedding_model = SentenceTransformer(LOCAL_BGE_M3, device='cpu')
        
        linker = EnhancedEntityLinker(
            entity_linking_config=config,
            path_config=None,
            knowledge_graph=None,
            embedding_model=local_embedding_model
        )
        
        # 构建测试实体数据库
        test_entities = [
            {'id': '1', 'name': '主键', 'type': 'database_concept', 'definition': '表中唯一标识每一行的列或列组合'},
            {'id': '2', 'name': '外键', 'type': 'database_concept', 'definition': '指向另一表主键的列'},
            {'id': '3', 'name': '索引', 'type': 'database_concept', 'definition': '提高查询速度的数据结构'},
            {'id': '4', 'name': '数据库', 'type': 'concept', 'definition': '存储和管理数据的系统'},
            {'id': '5', 'name': '表', 'type': 'concept', 'definition': '数据库中存储数据的结构'},
            {'id': '6', 'name': '事务', 'type': 'concept', 'definition': '数据库操作的逻辑单元'},
            {'id': '7', 'name': 'SQL', 'type': 'language', 'definition': '结构化查询语言'},
            {'id': '8', 'name': '视图', 'type': 'concept', 'definition': '虚拟表，基于查询结果'},
            {'id': '9', 'name': '触发器', 'type': 'concept', 'definition': '自动执行的存储过程'},
            {'id': '10', 'name': '存储过程', 'type': 'concept', 'definition': '预编译的SQL代码集合'}
        ]
        
        linker.build_entity_database(test_entities)
        print(f"✓ 构建了 {len(test_entities)} 个实体的数据库")
        
        # 生成模拟训练数据
        print("\n生成模拟训练数据...")
        import numpy as np
        
        training_data = []
        np.random.seed(42)
        
        queries = [
            "主键和外键的关系",
            "如何创建索引",
            "数据库表的结构",
            "事务的作用",
            "SQL查询优化"
        ]
        
        entities_list = [e['name'] for e in test_entities]
        
        for i in range(50):
            query = np.random.choice(queries)
            start_entity = np.random.choice(entities_list)
            
            # 随机选择目标实体
            num_targets = np.random.randint(1, 4)
            target_entities = np.random.choice(entities_list, num_targets, replace=False).tolist()
            
            training_data.append({
                'query': query,
                'start_entity': start_entity,
                'target_entities': target_entities
            })
        
        print(f"生成了 {len(training_data)} 条训练样本")
        
        # 训练路径优化器
        print("\n开始训练路径优化器...")
        try:
            history = linker.train_path_optimizer(training_data, epochs=5)
            
            print("✓ 路径优化器训练完成")
            
            if history:
                print("\n训练历史:")
                for epoch, (critic_loss, actor_loss, epsilon) in enumerate(zip(
                    history.get('critic_loss', []),
                    history.get('actor_loss', []),
                    history.get('epsilon', [])
                ), 1):
                    print(f"  Epoch {epoch}: critic_loss={critic_loss:.4f}, actor_loss={actor_loss:.4f}, epsilon={epsilon:.4f}")
            
            # 测试多跳查询
            print("\n测试多跳查询...")
            test_result = linker.multi_hop_query(
                query="主键和外键的关系",
                start_entity="主键",
                max_hops=2,
                use_rl=False
            )
            
            print(f"查询: {test_result.query}")
            print(f"置信度: {test_result.confidence:.4f}")
            print(f"路径数量: {len(test_result.paths)}")
            print(f"推理步骤: {len(test_result.reasoning_chain)}")
            
            if test_result.reasoning_chain:
                print("推理链:")
                for step in test_result.reasoning_chain:
                    print(f"  {step}")
            
            return True
            
        except Exception as e:
            print(f"! 路径优化器训练遇到问题: {e}")
            print("使用传统BFS搜索作为备选")
            return False
            
    except Exception as e:
        print(f"✗ 路径优化器初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    print("\n" + "=" * 80)
    print("开始本地模型配置和训练")
    print("=" * 80)
    print()
    
    results = {
        'entity_linker_patch': False,
        'learning_to_rank': False,
        'path_optimizer': False
    }
    
    # 1. 修改实体链接器配置
    try:
        patch_entity_linker()
        results['entity_linker_patch'] = True
    except Exception as e:
        print(f"✗ 修改实体链接器失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 2. 训练学习排序模型
    try:
        results['learning_to_rank'] = train_learning_to_rank()
    except Exception as e:
        print(f"✗ 训练学习排序模型失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 3. 训练路径优化器
    try:
        results['path_optimizer'] = train_path_optimizer()
    except Exception as e:
        print(f"✗ 训练路径优化器失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 打印总结
    print("\n" + "=" * 80)
    print("训练总结")
    print("=" * 80)
    print(f"实体链接器配置修改: {'✓ 成功' if results['entity_linker_patch'] else '✗ 失败'}")
    print(f"学习排序模型训练: {'✓ 成功' if results['learning_to_rank'] else '✗ 失败'}")
    print(f"路径优化器训练: {'✓ 成功' if results['path_optimizer'] else '✗ 失败'}")
    
    success_count = sum(1 for v in results.values() if v)
    print(f"\n总体: {success_count}/3 任务完成")
    print("=" * 80)
    
    return results


if __name__ == "__main__":
    main()
