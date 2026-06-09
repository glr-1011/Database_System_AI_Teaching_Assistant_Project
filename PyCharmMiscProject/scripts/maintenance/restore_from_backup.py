import json
import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from infrastructure.database.vector.chroma_vector_store import ChromaVectorStore


def restore_from_backup():
    """从备份集合恢复数据到主集合"""
    # 配置路径
    db_path = "./chroma_db"
    backup_collection = "backup"
    main_collection = "main"
    
    # 加载备份元数据
    backup_metadata_path = os.path.join(db_path, "backup_metadata.json")
    with open(backup_metadata_path, 'r', encoding='utf-8') as f:
        backup_metadata = json.load(f)
    
    print(f"备份信息: {backup_metadata}")
    
    # 加载主集合元数据
    main_metadata_path = os.path.join(db_path, "main_metadata.json")
    with open(main_metadata_path, 'r', encoding='utf-8') as f:
        main_metadata = json.load(f)
    
    print(f"主集合信息: {main_metadata}")
    
    # 初始化存储对象
    backup_store = ChromaVectorStore(db_path=db_path, collection_name=backup_collection)
    main_store = ChromaVectorStore(db_path=db_path, collection_name=main_collection)
    
    # 获取备份集合中的所有文档
    print("正在读取备份集合中的文档...")
    backup_docs = backup_store.get_all_documents()
    print(f"备份集合中有 {len(backup_docs)} 个文档")
    
    # 获取主集合当前文档数
    main_stats = main_store.get_collection_stats()
    current_count = main_stats['document_count']
    print(f"主集合当前有 {current_count} 个文档")
    
    # 批量添加文档到主集合
    if backup_docs:
        print("正在将备份文档添加到主集合...")
        
        # 准备批量添加的数据
        documents = [doc['content'] for doc in backup_docs]
        metadatas = [doc['metadata'] for doc in backup_docs]
        
        # 生成新的ID，避免冲突
        ids = [f"doc_{current_count + i}" for i in range(len(backup_docs))]
        
        # 批量添加
        added_ids = main_store.add_documents(documents, metadatas, ids)
        print(f"成功添加 {len(added_ids)} 个文档到主集合")
        
        # 更新主集合元数据
        new_count = current_count + len(backup_docs)
        main_metadata['document_count'] = new_count
        
        with open(main_metadata_path, 'w', encoding='utf-8') as f:
            json.dump(main_metadata, f, ensure_ascii=False, indent=2)
        
        print(f"已更新主集合元数据，新的文档数: {new_count}")
    else:
        print("备份集合中没有文档")
    
    # 验证结果
    final_stats = main_store.get_collection_stats()
    print(f"恢复完成！主集合最终文档数: {final_stats['document_count']}")


if __name__ == "__main__":
    restore_from_backup()
