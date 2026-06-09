# 实体链接增强模块

本模块提供了基于语义相似度的实体链接功能，支持模糊匹配、实体歧义处理和强化学习多跳查询路径优化。

## 功能特性

### 1. 语义相似度实体链接 (Semantic Entity Linking)
- 基于BERT嵌入的语义相似度计算
- 多策略候选生成（精确匹配、语义匹配、模糊匹配）
- 上下文感知的实体消歧
- 置信度评估和阈值控制

### 2. 模糊实体匹配 (Fuzzy Entity Matching)
- 编辑距离匹配（Levenshtein距离）
- N-gram相似度
- 拼音匹配（中文支持）
- 缩写展开匹配
- Jaccard相似度

### 3. 实体歧义处理 (Entity Disambiguation)
- 基于上下文的实体消歧
- 基于实体共现的消歧
- 基于知识图谱结构的消歧
- 多实体联合消歧

### 4. 强化学习多跳查询优化 (RL Path Optimization)
- Actor-Critic路径选择算法
- 路径搜索空间建模
- 在线学习和策略更新
- 路径质量评估

## 安装依赖

```bash
pip install sentence-transformers torch numpy
# 可选：拼音支持
pip install pypinyin
```

## 快速开始

### 基本使用

```python
from core.knowledge.entity_linking import (
    SemanticEntityLinker,
    EntityLinkingConfig,
    FuzzyEntityMatcher,
    EntityDisambiguator,
    EnhancedEntityLinker
)

# 准备实体数据
entities = [
    {
        'id': 'entity_001',
        'name': '关系数据库',
        'type': 'concept',
        'description': '基于关系模型的数据库管理系统',
        'aliases': ['关系型数据库', 'RDBMS', 'Relational Database']
    },
    # ... 更多实体
]

# 创建增强实体链接器
linker = EnhancedEntityLinker()

# 构建实体数据库
linker.build_entity_database(entities)

# 执行实体链接
result = linker.link('关系型数据库', context='关系型数据库使用表存储数据')

print(f"链接实体: {result.entity_name}")
print(f"置信度: {result.confidence}")
print(f"方法: {result.linking_method}")
```

### 多跳查询

```python
# 执行多跳查询
query_result = linker.multi_hop_query(
    query="关系数据库中的主键有什么作用？",
    start_entity="entity_001",
    max_hops=3,
    use_rl=True
)

print(f"查询: {query_result.query}")
print(f"推理路径:")
for step in query_result.reasoning_chain:
    print(f"  - {step}")
```

### 与知识图谱集成

```python
from core.knowledge.entity_linking.kg_integration import (
    KnowledgeGraphEntityLinker,
    integrate_with_existing_kg
)

# 假设已有知识图谱实例 kg
kg_linker = integrate_with_existing_kg(kg)

# 处理查询
result = kg_linker.process_query(
    "什么是数据库范式？",
    use_multi_hop=True,
    max_hops=3
)

print(f"链接的实体: {[e.entity_name for e in result.linked_entities]}")
print(f"推理路径: {result.reasoning_path}")
```

## 模块结构

```
entity_linking/
├── __init__.py                    # 模块入口
├── semantic_entity_linker.py      # 语义实体链接
├── fuzzy_matcher.py               # 模糊匹配
├── disambiguation.py              # 实体消歧
├── rl_path_optimizer.py           # 强化学习路径优化
├── enhanced_entity_linker.py      # 增强链接器（整合）
├── kg_integration.py              # 知识图谱集成
└── example_usage.py               # 使用示例
```

## 配置选项

### EntityLinkingConfig

```python
config = EntityLinkingConfig(
    embedding_model="BAAI/bge-m3",    # 嵌入模型
    semantic_threshold=0.75,           # 语义匹配阈值
    fuzzy_threshold=0.60,              # 模糊匹配阈值
    max_candidates=10,                 # 最大候选数
    use_context_disambiguation=True,   # 使用上下文消歧
    context_window=50                  # 上下文窗口大小
)
```

### PathOptimizationConfig

```python
config = PathOptimizationConfig(
    state_dim=256,                     # 状态维度
    action_dim=4,                      # 动作维度
    hidden_dim=128,                    # 隐藏层维度
    learning_rate=1e-4,                # 学习率
    gamma=0.99,                        # 折扣因子
    max_path_length=5,                 # 最大路径长度
    epsilon_start=1.0,                 # 初始探索率
    epsilon_end=0.1                    # 最终探索率
)
```

## 算法说明

### 语义相似度计算

使用预训练的BERT模型（如BAAI/bge-m3）计算实体提及和候选实体之间的余弦相似度：

```
similarity = cos_sim(embedding(mention), embedding(entity))
```

### 模糊匹配算法

1. **编辑距离**: 计算字符串之间的最小编辑距离
2. **N-gram**: 基于字符/词N-gram的Jaccard相似度
3. **拼音匹配**: 将中文转换为拼音后进行匹配

### 实体消歧策略

1. **上下文嵌入**: 计算上下文与实体描述的相似度
2. **共现图**: 基于实体在历史文档中的共现关系
3. **知识图谱结构**: 基于实体在KG中的连接关系

### 强化学习路径优化

使用Actor-Critic算法：
- **Actor**: 学习策略 π(a|s)，选择最优动作
- **Critic**: 评估状态价值 V(s)
- **奖励函数**: 基于路径质量和答案相关性

## 性能优化

1. **嵌入缓存**: 预计算并缓存实体嵌入
2. **批量处理**: 支持批量实体链接
3. **索引优化**: 使用N-gram索引加速模糊匹配

## 使用示例

运行示例代码：

```bash
cd PyCharmMiscProject
python core/knowledge/entity_linking/example_usage.py
```

## 注意事项

1. 首次运行时会下载预训练模型，可能需要一些时间
2. 建议使用GPU加速嵌入计算
3. 实体数据库构建是一次性操作，可以保存缓存

## 扩展开发

### 添加自定义匹配算法

```python
class CustomMatcher:
    def match(self, query: str, entities: List[Dict]) -> List[MatchResult]:
        # 实现自定义匹配逻辑
        pass

# 在EnhancedEntityLinker中使用
linker.custom_matcher = CustomMatcher()
```

### 训练强化学习模型

```python
# 准备训练数据
training_data = [
    {
        'query': '查询文本',
        'start_entity': 'entity_001',
        'target_entities': ['entity_002', 'entity_003']
    },
    # ...
]

# 训练
history = linker.train_path_optimizer(training_data, epochs=10)
```

## 许可证

本项目遵循与原项目相同的许可证。