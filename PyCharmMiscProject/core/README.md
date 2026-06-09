# 数据库课程AI助教系统 - 核心类说明

## 概述

本项目为《数据库系统》课程提供AI助教功能，整合了知识库管理、检索增强生成（RAG）、SQL调优、实验推荐等核心功能。

## 核心类架构

### 1. KnowledgeBase（知识库管理类）

**文件位置**: `core/knowledge_base.py`

**功能**:
- 管理课程专属知识库，包括课件、习题、实验、问答等多模态教学资源
- 维护知识图谱，建立知识点之间的关联关系
- 支持知识节点的增删改查
- 分析学生高频错误，动态更新知识图谱

**主要方法**:
- `add_knowledge_node()`: 添加知识节点
- `add_relation()`: 添加知识节点间的关联关系
- `get_related_knowledge()`: 获取相关知识节点
- `get_high_frequency_errors()`: 获取高频错误知识点
- `search_knowledge()`: 在知识库中搜索

### 2. DocumentProcessor（文档处理类）

**文件位置**: `core/document_processor.py`

**功能**:
- 处理多模态教学资源（文本、PDF、Markdown等）
- 文本分块和元数据提取
- 技术术语增强
- 批量处理目录中的文件

**主要方法**:
- `split_text_into_chunks()`: 将文本分割成块
- `enhance_technical_terms()`: 增强技术术语表达
- `process_directory()`: 处理目录中的所有文件
- `extract_metadata_from_filename()`: 从文件名提取元数据

### 3. VectorStore（向量存储类）

**文件位置**: `core/vector_store.py`

**功能**:
- 基于ChromaDB的向量数据库管理
- 文档向量化存储和检索
- 支持批量操作和元数据过滤

**主要方法**:
- `add_documents()`: 添加文档到向量存储
- `similarity_search()`: 相似度搜索
- `hybrid_search()`: 混合搜索（向量+元数据过滤）
- `get_collection_stats()`: 获取集合统计信息

### 4. Retriever（检索器类）

**文件位置**: `core/retriever.py`

**功能**:
- 提供多种检索策略
- 向量相似度检索
- 关键词匹配检索
- 混合检索和语义检索
- 结果重排序

**主要方法**:
- `retrieve()`: 检索相关文档
- `retrieve_with_filter()`: 带过滤条件的检索
- `retrieve_prerequisite_knowledge()`: 检索前置知识
- `rerank_results()`: 重新排序检索结果

### 5. RAGPipeline（RAG管道类）

**文件位置**: `core/rag_pipeline.py`

**功能**:
- 整合检索器和大模型
- 构建上下文和提示词
- 调用大模型生成回答
- 管理对话历史
- 评估回答质量

**主要方法**:
- `answer_question()`: 回答问题的完整流程
- `answer_with_sources()`: 回答问题并返回来源信息
- `batch_answer()`: 批量回答问题
- `evaluate_answer_quality()`: 评估回答质量

### 6. SQLOptimizer（SQL调优模块类）

**文件位置**: `core/sql_optimizer.py`

**功能**:
- SQL语法分析
- 性能瓶颈识别
- 优化方案生成
- 索引建议
- 执行计划分析

**主要方法**:
- `analyze_sql()`: 分析SQL语句
- `generate_optimization_plan()`: 生成优化方案
- `explain_query()`: 解释查询执行计划
- `validate_syntax()`: 验证SQL语法
- `optimize_sql()`: 自动优化SQL语句

### 7. ExperimentRecommender（实验推荐模块类）

**文件位置**: `core/experiment_recommender.py`

**功能**:
- 基于学习进度的实验推荐
- 基于知识掌握情况的个性化推荐
- 实验难度匹配
- 学生进度跟踪
- 知识缺口分析

**主要方法**:
- `recommend_experiments()`: 为学生推荐实验
- `update_student_progress()`: 更新学生进度
- `get_student_progress()`: 获取学生进度
- `get_learning_path()`: 获取学习路径
- `analyze_knowledge_gaps()`: 分析知识缺口

### 8. DatabaseTutor（AI助教主类）

**文件位置**: `core/database_tutor.py`

**功能**:
- 整合所有功能模块，提供统一接口
- 课程答疑
- SQL调优
- 实验推荐
- 知识库管理
- 会话管理

**主要方法**:
- `answer_question()`: 回答学生问题
- `optimize_sql()`: 优化SQL语句
- `recommend_experiments()`: 推荐实验
- `build_knowledge_base()`: 构建知识库
- `get_system_statistics()`: 获取系统统计信息

## 使用示例

### 基本使用

```python
from core import DatabaseTutor

# 初始化AI助教
tutor = DatabaseTutor(
    db_path="./chroma_db",
    collection_name="database_course",
    embedding_model="BAAI/bge-large-zh"
)

# 构建知识库
build_result = tutor.build_knowledge_base(
    data_directory="./course_materials",
    file_extensions=['.txt', '.md', '.pdf']
)

```

### 课程答疑

```python
# 回答问题
answer_result = tutor.answer_question(
    question="什么是数据库的三范式？",
    session_id="student_001",
    top_k=5,
    retrieval_strategy="hybrid"
)

print(f"回答: {answer_result['answer']}")
print(f"来源: {answer_result['sources']}")
```

### SQL调优

```python
# 优化SQL
optimization_result = tutor.optimize_sql(
    "SELECT * FROM users WHERE name LIKE '%张%'"
)

print(f"优化建议: {optimization_result['optimization_plan']['optimizations']}")
print(f"索引建议: {optimization_result['optimization_plan']['index_suggestions']}")
```

### 实验推荐

```python
# 推荐实验
recommendation_result = tutor.recommender_experiments(
    student_id="student_001",
    top_n=3
)

for rec in recommendation_result['recommendations']:
    print(f"实验: {rec['experiment']['title']}")
    print(f"推荐原因: {rec['reason']}")
```

### 学生进度管理

```python
# 查询学生进度
progress_result = tutor.get_student_progress("student_001")
print(f"完成率: {progress_result['progress']['completion_rate']}")

# 更新学生进度
tutor.update_student_progress(
    student_id="student_001",
    experiment_id="exp_001",
    performance={'score': 85, 'time_spent': 50}
)
```

## 环境配置

### 必需的Python包

```
sentence-transformers
chromadb
python-dotenv
tencentcloud-sdk-python  # 如果使用腾讯混元模型
openai  # 如果使用OpenAI模型
```

### 环境变量

创建 `.env` 文件并配置以下变量：

```
# LLM提供商配置
LLM_PROVIDER=tencent  # 或 openai

# 腾讯混元配置
TENCENT_SECRET_ID=your_secret_id
TENCENT_SECRET_KEY=your_secret_key
TENCENT_REGION=ap-beijing
TENCENT_HUNYUAN_MODEL=hunyuan-pro

# OpenAI配置
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-3.5-turbo

# LLM参数
LLM_TEMPERATURE=0.3
LLM_MAX_TOKENS=1024
```

## 项目特色

1. **领域垂直性**: 专门针对《数据库系统》课程设计，解决抽象理论、SQL调试等专业问题
2. **双引擎驱动**: "领域微调+课程知识库"双引擎，提升专业术语理解能力
3. **知识图谱**: 建立课程知识体系，支持知识点关联和前置知识检索
4. **个性化推荐**: 基于学习进度和知识掌握情况推荐实验
5. **模块化设计**: 各功能模块独立，易于扩展和维护
6. **可迁移架构**: 可快速适配其他理工课程

## 运行示例

```bash
cd PyCharmMiscProject/core
python example_usage.py
```

## 技术栈

- **向量数据库**: ChromaDB
- **嵌入模型**: BAAI/bge-large-zh
- **大模型**: 腾讯混元 / OpenAI
- **检索策略**: 向量检索、关键词检索、混合检索、语义检索
- **重排序算法**: 倒数排名融合（RRF）、最大边际相关性（MMR）

## 注意事项

1. 首次使用需要构建知识库，确保课程资料已准备好
2. 需要配置相应的API密钥才能使用大模型功能
3. 建议根据实际需求调整检索参数和提示词词模板
4. 定期更新知识库以保持内容的时效性
