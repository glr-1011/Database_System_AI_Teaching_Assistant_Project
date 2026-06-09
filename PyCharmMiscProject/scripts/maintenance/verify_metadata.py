import os
import sys
import json

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.database.memory_vector_store import MemoryVectorStore


def verify_metadata():
    """验证向量数据库的元数据是否包含课件、页码、关键词"""
    
    print("=" * 80)
    print("验证向量数据库元数据")
    print("=" * 80)
    
    # 初始化向量存储
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory_db")
    
    try:
        vector_store = MemoryVectorStore(
            db_path=db_path,
            collection_name="database_course",
            embedding_model="BAAI/bge-m3"
        )
        
        print(f"✅ 向量存储初始化成功")
        print(f"   数据库路径: {db_path}")
        print(f"   文档数量: {len(vector_store.documents)}")
        print()
        
        # 检查元数据
        print("检查元数据字段...")
        print("-" * 80)
        
        # 随机抽样检查
        sample_size = min(10, len(vector_store.documents))
        sample_indices = list(range(0, len(vector_store.documents), max(1, len(vector_store.documents) // sample_size)))[:sample_size]
        
        required_fields = ['source', 'page', 'keywords']
        optional_fields = ['course', 'chapter', 'total_pages']
        
        all_valid = True
        field_counts = {field: 0 for field in required_fields}
        
        for idx in sample_indices:
            # 获取文档信息
            doc_content = vector_store.documents[idx]
            metadata = vector_store.metadatas[idx]
            doc_id = vector_store.ids[idx]
            
            print(f"\n样本 {idx + 1}:")
            print(f"  ID: {doc_id[:50]}...")
            print(f"  内容预览: {doc_content[:100]}...")
            print(f"  元数据:")
            
            # 检查必需字段
            for field in required_fields:
                if field in metadata:
                    field_counts[field] += 1
                    value = metadata[field]
                    if field == 'keywords' and isinstance(value, list):
                        print(f"    ✓ {field}: {len(value)} 个关键词")
                        if value:
                            print(f"      示例: {value[:3]}")
                    else:
                        print(f"    ✓ {field}: {value}")
                else:
                    print(f"    ✗ {field}: 缺失")
                    all_valid = False
            
            # 显示可选字段
            for field in optional_fields:
                if field in metadata:
                    value = metadata[field]
                    print(f"    ○ {field}: {value}")
        
        # 统计结果
        print("\n" + "=" * 80)
        print("元数据统计结果")
        print("=" * 80)
        
        total_docs = len(vector_store.documents)
        
        # 统计所有文档的元数据字段
        for field in required_fields:
            count = sum(1 for metadata in vector_store.metadatas if field in metadata)
            percentage = (count / total_docs) * 100
            status = "✅" if percentage == 100 else "⚠️" if percentage > 80 else "❌"
            print(f"{status} {field}: {count}/{total_docs} ({percentage:.1f}%)")
        
        print()
        
        if all_valid:
            print("✅ 所有样本的必需元数据字段都存在！")
        else:
            print("⚠️ 部分样本缺少必需的元数据字段")
        
        print()
        
        # 测试检索功能
        print("=" * 80)
        print("测试检索功能")
        print("=" * 80)
        
        test_queries = [
            "What is database normalization?",
            "Explain ACID properties",
            "What are different types of indexes?"
        ]
        
        for query in test_queries:
            print(f"\n查询: {query}")
            results = vector_store.similarity_search(query, top_k=3)
            
            if results:
                print(f"  ✓ 找到 {len(results)} 个结果")
                for i, result in enumerate(results, 1):
                    # result 是字典，包含 content, metadata, similarity 等字段
                    metadata = result.get('metadata', {})
                    print(f"    [{i}] 来源: {metadata.get('source', '未知')}")
                    print(f"        页码: {metadata.get('page', '未知')}")
                    print(f"        关键词: {len(metadata.get('keywords', []))} 个")
                    print(f"        相似度: {result.get('similarity', 0):.4f}")
            else:
                print(f"  ✗ 未找到结果")
        
        print("\n" + "=" * 80)
        print("验证完成")
        print("=" * 80)
        
        return all_valid
        
    except Exception as e:
        print(f"❌ 验证失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = verify_metadata()
    sys.exit(0 if success else 1)