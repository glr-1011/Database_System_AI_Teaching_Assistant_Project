# Advanced Retrieval - 高级检索优化包

本包包含向量数据库检索、离线问答系统的各种优化实现，旨在提高检索质量、内容整合效果和翻译性能。

## 目录结构

```
advanced_retrieval/
├── faiss_optimization/          # FAISS索引优化
│   ├── incremental_index.py     # 增量FAISS索引更新
│   └── index_compression.py     # FAISS索引压缩
├── content_integration/         # 内容整合优化
│   ├── coherent_integrator.py   # 逻辑连贯性改进
│   └── reference_annotator.py   # 引用标注功能
├── translation_optimization/    # 翻译优化
│   ├── lightweight_translator.py # 轻量级翻译模型
│   └── term_mapping.py          # 中英文术语映射表
└── ml_training/                 # 机器学习训练
    ├── offline_ml_trainer.py    # 离线ML训练器
    └── train_example.py         # 训练示例
```

## 功能特性

### 1. FAISS索引优化

#### 增量FAISS索引更新
- 避免每次都重建索引，提高更新效率
- 支持增量添加和删除向量
- 自动维护索引元数据
- 支持索引持久化和恢复

#### FAISS索引压缩
- IVF（倒排文件索引）压缩
- PQ（乘积量化）压缩
- OPQ（优化的乘积量化）压缩
- 自动选择最优压缩策略
- 性能基准测试

### 2. 内容整合优化

#### 逻辑连贯性改进
- 提高整合内容的逻辑连贯性
- 确保句子间的语序通顺
- 智能的内容整合算法
- 上下文感知的内容排序
- 支持不同类型问题的专门处理

#### 引用标注功能
- 在回答中明确标注参考资料的来源和页码
- 智能的引用格式化
- 支持多种引用样式（学术、数字、括号）
- 引用去重和合并
- 引用有效性验证

### 3. 翻译优化

#### 轻量级翻译模型
- 使用轻量级的离线翻译模型（Helsinki-NLP/opus-mt-zh-en）
- 多策略翻译处理（离线模型、Google翻译、关键词映射）
- 翻译缓存机制
- 翻译质量评估
- 基于上下文的翻译

#### 中英文术语映射表
- 包含500+数据库相关术语的中英文映射
- 支持双向翻译
- 覆盖数据库规范化的核心概念
- 支持扩展自定义术语

### 4. 机器学习训练

#### 离线ML训练器
- 训练不需要联网的机器学习模型
- 支持多种算法（随机森林、梯度提升、逻辑回归、SVM）
- 自动特征提取和模型选择
- 模型评估和持久化
- 超参数调优

#### 相关性分类器
- 专门用于判断检索结果的相关性
- 基于查询-文档对的特征提取
- 支持多级相关性分类（不相关、相关、非常相关）

#### 质量评估器
- 专门用于评估内容质量
- 基于文本特征和元数据的综合评估
- 支持多级质量分类（低质量、中等质量、高质量）

## 安装依赖

```bash
# 基础依赖
pip install numpy

# FAISS索引优化
pip install faiss-cpu  # 或 faiss-gpu

# 内容整合优化
pip install jieba

# 翻译优化
pip install transformers
pip install googletrans==4.0.0-rc1

# 机器学习训练
pip install scikit-learn
```

## 使用示例

### 1. 增量FAISS索引更新

```python
from advanced_retrieval.faiss_optimization import IncrementalFAISSIndex
import numpy as np

# 创建增量索引
index = IncrementalFAISSIndex(
    index_path="./faiss_index",
    dimension=1024,
    index_type="ivf",
    use_compression=True
)

# 添加向量
vectors = np.random.rand(100, 1024).astype(np.float32)
index.add_vectors(vectors)

# 搜索
query_vector = np.random.rand(1024).astype(np.float32)
results = index.search(query_vector, k=5)

# 保存索引
index.save()

# 获取统计信息
stats = index.get_stats()
print(stats)
```

### 2. FAISS索引压缩

```python
from advanced_retrieval.faiss_optimization import FAISSCompressor
import numpy as np

# 创建压缩器
compressor = FAISSCompressor(dimension=1024)

# 生成测试向量
vectors = np.random.rand(10000, 1024).astype(np.float32)

# IVF压缩
ivf_result = compressor.compress_ivf(vectors, nlist=100)

# PQ压缩
pq_result = compressor.compress_pq(vectors, nbits=8)

# 自动选择最优压缩策略
best_result = compressor.auto_compress(vectors, target_compression_ratio=2.0)

# 性能基准测试
queries = np.random.rand(100, 1024).astype(np.float32)
benchmark_results = compressor.benchmark_compression(vectors, queries, k=10)
```

### 3. 逻辑连贯性改进

```python
from advanced_retrieval.content_integration import ContentIntegrator

# 创建内容整合器
integrator = ContentIntegrator()

# 准备检索结果
question = "什么是数据库规范化？"
results = [
    {
        'content': '数据库规范化是组织数据库表以减少数据冗余的过程。',
        'metadata': {'chapter': '1', 'page': '10'},
        'score': 0.95
    },
    {
        'content': '规范化的主要目的是消除数据冗余，提高数据完整性。',
        'metadata': {'chapter': '1', 'page': '12'},
        'score': 0.90
    }
]

# 整合内容
integrated_content = integrator.integrate_content(question, results, max_length=2000)
print(integrated_content)
```

### 4. 引用标注功能

```python
from advanced_retrieval.content_integration import ReferenceAnnotator

# 创建引用标注器
annotator = ReferenceAnnotator(citation_style="academic")

# 准备回答和来源
answer = "数据库规范化是组织数据库表以减少数据冗余的过程。规范化的主要目的是消除数据冗余，提高数据完整性。"
sources = [
    {
        'source': '数据库系统概论',
        'chapter': '1',
        'page': '10',
        'content': '数据库规范化是组织数据库表以减少数据冗余的过程。',
        'score': 0.95,
        'relevance_score': 0.92
    },
    {
        'source': '数据库系统概论',
        'chapter': '1',
        'page': '12',
        'content': '规范化的主要目的是消除数据冗余，提高数据完整性。',
        'score': 0.90,
        'relevance_score': 0.88
    }
]

# 添加引用标注
result = annotator.annotate_answer(answer, sources, inline_citations=True)
print(result['annotated_answer'])
print("\n参考文献:")
for ref in result['references']:
    print(f"{ref['citation']} {ref['source']}（第{ref['chapter']}章，第{ref['page']}页）")
```

### 5. 轻量级翻译模型

```python
from advanced_retrieval.translation_optimization import LightweightTranslator

# 创建翻译器
translator = LightweightTranslator(
    model_name="Helsinki-NLP/opus-mt-zh-en",
    cache_size=1000
)

# 翻译文本
result = translator.translate(
    text="什么是数据库规范化？",
    source_lang="zh",
    target_lang="en"
)
print(f"翻译结果: {result['translated_text']}")
print(f"翻译质量: {result['quality_score']:.2f}")

# 自动检测语言并翻译
result = translator.auto_translate("What is database normalization?", target_lang="zh")
print(f"翻译结果: {result['translated_text']}")

# 获取统计信息
stats = translator.get_stats()
print(stats)
```

### 6. 机器学习训练

```python
from advanced_retrieval.ml_training import RelevanceClassifier, QualityEstimator

# 训练相关性分类器
relevance_classifier = RelevanceClassifier(model_dir="./models/relevance")

# 准备训练数据
queries = ["什么是数据库规范化？", "什么是主键？"]
documents = ["数据库规范化是组织数据库表的过程。", "主键是表中唯一标识每一行的字段。"]
relevance_labels = [2, 2]  # 2: 非常相关

# 训练模型
results = relevance_classifier.train_relevance(
    queries=queries,
    documents=documents,
    relevance_labels=relevance_labels
)

# 保存模型
model_path = relevance_classifier.save_model("relevance_classifier")

# 预测相关性
predictions = relevance_classifier.predict_relevance(
    query="什么是数据库规范化？",
    documents=["数据库规范化是组织数据库表的过程。", "Python是一种编程语言。"]
)

for pred in predictions:
    print(f"文档: {pred['document']}")
    print(f"相关性: {pred['prediction']}, 置信度: {pred['confidence']:.4f}")

# 训练质量评估器
quality_estimator = QualityEstimator(model_dir="./models/quality")

# 准备训练数据
contents = [
    "数据库规范化是组织数据库表以减少数据冗余和提高数据完整性的过程。",
    "这是一个短句子。"
]
quality_labels = [2, 0]  # 2: 高质量, 0: 低质量

# 训练模型
results = quality_estimator.train_quality(
    contents=contents,
    quality_labels=quality_labels
)

# 评估质量
predictions = quality_estimator.estimate_quality([
    "数据库规范化是组织数据库表的过程。",
    "这是一个长而详细的解释，包含了多个方面的内容，提供了丰富的信息。"
])

for pred in predictions:
    print(f"内容: {pred['content']}")
    print(f"质量: {pred['quality_level']}, 置信度: {pred['confidence']:.4f}")
```

## 训练示例

运行训练示例脚本：

```bash
cd advanced_retrieval/ml_training
python train_example.py
```

这将演示如何：
1. 创建示例训练数据
2. 训练相关性分类器
3. 训练质量评估器
4. 保存和加载模型
5. 使用模型进行预测

## 性能优化建议

### FAISS索引优化
1. 根据数据规模选择合适的索引类型：
   - 小数据集（<10K）：使用Flat索引
   - 中等数据集（10K-100K）：使用IVF索引
   - 大数据集（>100K）：使用IVFPQ或OPQ索引

2. 调整参数：
   - nlist：聚类中心数量，通常为数据量的1/100到1/10
   - nbits：PQ压缩位数，通常为8或16
   - M：OPQ子向量数量，通常为8-32

### 内容整合优化
1. 根据问题类型选择合适的整合策略
2. 合理设置最大回答长度
3. 利用元数据信息提高整合质量

### 翻译优化
1. 启用翻译缓存减少重复翻译
2. 使用轻量级模型提高翻译速度
3. 扩展术语映射表提高专业术语翻译准确性

### 机器学习优化
1. 收集足够的训练数据
2. 进行特征工程和特征选择
3. 使用交叉验证评估模型性能
4. 进行超参数调优

## 注意事项

1. **FAISS依赖**：需要安装faiss-cpu或faiss-gpu才能使用FAISS索引优化功能
2. **Transformers依赖**：需要安装transformers才能使用高级翻译功能
3. **scikit-learn依赖**：需要安装scikit-learn才能使用机器学习训练功能
4. **模型大小**：离线翻译模型较大，首次加载需要下载
5. **训练数据**：机器学习模型需要足够的训练数据才能获得良好性能

## 扩展开发

### 添加新的压缩算法
在`index_compression.py`中添加新的压缩方法，参考现有的`compress_ivf`、`compress_pq`等方法。

### 添加新的整合策略
在`coherent_integrator.py`中添加新的内容整合方法，参考现有的`_build_definition_content`等方法。

### 添加新的翻译模型
在`lightweight_translator.py`中添加新的翻译模型，修改`model_name`参数即可。

### 添加新的机器学习模型
在`offline_ml_trainer.py`中添加新的模型类型，参考现有的模型初始化代码。

## 许可证

本包遵循项目的许可证协议。

## 联系方式

如有问题或建议，请联系项目维护者。