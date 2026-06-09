"""
检查新导入文档的元数据
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.database.memory_vector_store import MemoryVectorStore


def check_new_metadata():
    """检查新导入文档的元数据"""
    print("=" * 80)
    print("检查新导入文档的元数据")
    print("=" * 80)
    
    # 初始化向量存储（使用与import_courseware_pdf.py相同的路径）
    vector_store = MemoryVectorStore(
        db_path="./chroma_db",
        collection_name="database_course"
    )
    
    # 获取所有文档
    all_docs_content = vector_store.get_all_documents()
    all_metadatas = vector_store.metadatas
    all_ids = vector_store.ids
    
    print(f"总文档数: {len(all_docs_content)}")
    
    # 显示前5个文档的详细元数据
    print("\n前5个文档的详细元数据:")
    for i in range(min(5, len(all_docs_content))):
        print(f"\n[{i+1}] 文档ID: {all_ids[i]}")
        print(f"内容长度: {len(all_docs_content[i])}")
        print(f"内容预览: {all_docs_content[i][:200]}...")
        print(f"元数据: {all_metadatas[i]}")
        
        # 检查是否有source_type字段
        if 'source_type' in all_metadatas[i]:
            print(f"✓ source_type字段存在: {all_metadatas[i]['source_type']}")
        else:
            print(f"✗ source_type字段不存在")
    
    # 统计source_type字段
    print("\n" + "=" * 80)
    print("source_type字段统计")
    print("=" * 80)
    
    source_type_count = {}
    for metadata in all_metadatas:
        source_type = metadata.get('source_type', 'NOT_FOUND')
        source_type_count[source_type] = source_type_count.get(source_type, 0) + 1
    
    print(f"source_type字段分布:")
    for source_type, count in sorted(source_type_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  {source_type}: {count}")


if __name__ == "__main__":
    check_new_metadata()