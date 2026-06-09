import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from core.memory_vector_store import MemoryVectorStore

print("="*80)
print("向量数据库详细信息检查")
print("="*80)

db_path = os.path.join(os.path.dirname(__file__), "memory_db")

print(f"\n1. 向量数据库路径: {db_path}")

vector_store = MemoryVectorStore(db_path=db_path)

stats = vector_store.get_collection_stats()
print(f"\n2. 集合统计信息:")
print(f"   - 集合名称: {stats['collection_name']}")
print(f"   - 文档数量: {stats['document_count']}")
print(f"   - 数据库路径: {stats['db_path']}")

print(f"\n3. 嵌入模型信息:")
print(f"   - 模型名称: {vector_store.embedding_model}")
print(f"   - 模型类型: {'SentenceTransformer' if vector_store.embedding_function.model else '简单哈希嵌入'}")

print(f"\n4. 检查向量数据:")
print(f"   - 向量数量: {len(vector_store.embeddings)}")
if len(vector_store.embeddings) > 0:
    print(f"   - 向量维度: {len(vector_store.embeddings[0])}")
    print(f"   - 向量范围: [{min([min(v) for v in vector_store.embeddings]):.4f}, {max([max(v) for v in vector_store.embeddings]):.4f}]")

print(f"\n5. 检查元数据:")
print(f"   - 元数据数量: {len(vector_store.metadatas)}")
if len(vector_store.metadatas) > 0:
    print(f"   - 元数据示例: {vector_store.metadatas[0]}")

print(f"\n6. 检查文档内容:")
print(f"   - 文档数量: {len(vector_store.documents)}")
if len(vector_store.documents) > 0:
    print(f"   - 文档平均长度: {sum(len(doc) for doc in vector_store.documents) / len(vector_store.documents):.2f} 字符")
    print(f"   - 文档示例:")
    for i in range(min(3, len(vector_store.documents))):
        print(f"     文档{i+1}: {vector_store.documents[i][:100]}...")

print(f"\n7. 测试向量检索:")
test_queries = [
    "database normalization",
    "ACID transaction",
    "primary key foreign key",
    "SQL JOIN",
    "database design"
]

for query in test_queries:
    print(f"\n   查询: '{query}'")
    results = vector_store.similarity_search(query, top_k=3)
    print(f"   检索结果数: {len(results)}")
    for i, result in enumerate(results[:2], 1):
        print(f"     结果{i}: 相似度={result['similarity']:.4f}, 距离={result['distance']:.4f}")
        print(f"            内容: {result['content'][:80]}...")

print(f"\n8. 检查嵌入函数:")
print(f"   - 嵌入函数类型: {type(vector_store.embedding_function).__name__}")
print(f"   - 是否使用真实嵌入模型: {vector_store.embedding_function.model is not None}")

if vector_store.embedding_function.model is None:
    print(f"\n⚠️  警告: 嵌入模型加载失败，使用简单哈希嵌入")
    print(f"   这会导致向量检索质量严重下降！")
    print(f"   建议:")
    print(f"   1. 检查网络连接")
    print(f"   2. 检查模型缓存路径")
    print(f"   3. 重新下载BAAI/bge-m3模型")
else:
    print(f"\n✓ 嵌入模型加载成功")

print("\n" + "="*80)
print("检查完成")
print("="*80)
