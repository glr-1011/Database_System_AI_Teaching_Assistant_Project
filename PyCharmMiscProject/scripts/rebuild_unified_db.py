#!/usr/bin/env python3
"""
重建 unified_db 向量数据库
使用 BAAI/bge-m3 模型处理课件数据
"""

import os
import sys
import shutil

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core.database.memory_vector_store import MemoryVectorStore
from core.document.document_processor import DocumentProcessor

print("=" * 80)
print("重建 unified_db 向量数据库")
print("使用模型: BAAI/bge-m3")
print("=" * 80)

# 配置
db_path = os.path.join(project_root, "unified_db")
collection_name = "database_course_multilang"
# 使用 bge-large-zh 模型（bge-m3模型文件不完整）
embedding_model = "BAAI/bge-large-zh"

# 设置模型缓存路径（使用上级目录的model_cache）
model_cache_dir = os.path.join(os.path.dirname(project_root), "model_cache")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = model_cache_dir
print(f"  模型缓存路径: {model_cache_dir}")
print(f"  注意: 使用 {embedding_model} 模型（bge-m3模型文件不完整）")

# 课件目录
courseware_dirs = [
    os.path.join(os.path.dirname(project_root), "课件"),  # 中文课件
    os.path.join(project_root, "frontend", "courseware"),  # 英文课件
]

# 清理旧数据
print("\n清理旧数据...")
if os.path.exists(db_path):
    # 保留知识图谱文件
    kg_file = os.path.join(db_path, "knowledge_graph.json")
    kg_backup = None
    if os.path.exists(kg_file):
        kg_backup = kg_file + ".backup"
        shutil.copy2(kg_file, kg_backup)
        print(f"  备份知识图谱: {kg_file}")
    
    # 删除所有数据文件
    for file in os.listdir(db_path):
        file_path = os.path.join(db_path, file)
        if os.path.isfile(file_path):
            os.remove(file_path)
            print(f"  删除: {file}")
    
    # 恢复知识图谱
    if kg_backup and os.path.exists(kg_backup):
        shutil.copy2(kg_backup, kg_file)
        os.remove(kg_backup)
        print(f"  恢复知识图谱")

# 初始化向量存储
print(f"\n初始化向量存储...")
print(f"  数据库路径: {db_path}")
print(f"  集合名称: {collection_name}")
print(f"  嵌入模型: {embedding_model}")

vector_store = MemoryVectorStore(
    db_path=db_path,
    collection_name=collection_name,
    embedding_model=embedding_model,
    auto_save=True
)

# 初始化文档处理器
doc_processor = DocumentProcessor(chunk_size=150, chunk_overlap=30)

# 导入课件
print("\n导入课件数据...")
total_files = 0
success_count = 0
total_chunks = 0

for courseware_dir in courseware_dirs:
    if not os.path.exists(courseware_dir):
        print(f"\n  跳过不存在的目录: {courseware_dir}")
        continue
    
    print(f"\n  处理目录: {courseware_dir}")
    pdf_files = doc_processor.get_pdf_files_from_directory(courseware_dir)
    print(f"  找到 {len(pdf_files)} 个PDF文件")
    
    for pdf_path in pdf_files:
        total_files += 1
        try:
            print(f"\n  处理: {os.path.basename(pdf_path)}")
            
            processed = doc_processor.process_pdf(pdf_path, "数据库系统")
            
            if processed['status'] != 'success':
                print(f"    ❌ 处理失败: {processed.get('error', '未知错误')}")
                continue
            
            documents = []
            metadatas = []
            ids = []
            
            for i, chunk in enumerate(processed['chunks']):
                if isinstance(chunk, dict):
                    documents.append(chunk['content'])
                    chunk_metadata = processed['metadata'].copy()
                    chunk_metadata.update(chunk.get('metadata', {}))
                    chunk_metadata['chunk_index'] = i
                    chunk_metadata['total_chunks'] = len(processed['chunks'])
                    metadatas.append(chunk_metadata)
                else:
                    documents.append(chunk)
                    chunk_metadata = processed['metadata'].copy()
                    chunk_metadata['chunk_index'] = i
                    chunk_metadata['total_chunks'] = len(processed['chunks'])
                    metadatas.append(chunk_metadata)
                
                ids.append(f"{processed['filename']}_chunk_{i}")
            
            success = vector_store.add_documents(documents, metadatas, ids)
            
            if success:
                success_count += 1
                total_chunks += len(documents)
                print(f"    ✅ 成功导入 {len(documents)} 个分块")
            else:
                print(f"    ❌ 添加文档失败")
            
        except Exception as e:
            print(f"    ❌ 导入失败: {str(e)}")
            import traceback
            traceback.print_exc()

# 保存数据
print("\n保存数据...")
vector_store.save()

# 验证
print("\n" + "=" * 80)
print("验证数据库")
print("=" * 80)

stats = vector_store.get_collection_stats()
print(f"总文档数: {stats.get('document_count', 0)}")
print(f"集合名称: {stats.get('collection_name', 'unknown')}")
print(f"嵌入模型: {stats.get('embedding_model', 'unknown')}")

# 测试搜索
print("\n测试搜索...")
test_queries = [
    "什么是数据库",
    "SQL查询语句",
    "事务的ACID特性",
    "数据库范式",
]

for query in test_queries:
    print(f"\n  查询: {query}")
    results = vector_store.similarity_search(query, top_k=3)
    print(f"    找到 {len(results)} 个结果")
    for i, result in enumerate(results[:2]):
        content = result.get('content', '')[:50]
        similarity = result.get('similarity', 0)
        print(f"    结果 {i+1}: 相似度={similarity:.3f}, 内容={content}...")

print("\n" + "=" * 80)
print("重建完成!")
print("=" * 80)
print(f"总文件数: {total_files}")
print(f"成功: {success_count}")
print(f"失败: {total_files - success_count}")
print(f"总分块数: {total_chunks}")
