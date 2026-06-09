import os
import pickle
import json
import sys

# Add project root to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from core.database.memory_vector_store import MemoryVectorStore


def restore_from_backup_pickle():
    """从备份pickle文件恢复数据到主pickle文件"""
    # 配置路径
    db_path = "./chroma_db"
    backup_collection = "backup"
    main_collection = "main"
    
    # 加载备份数据
    backup_pkl_path = os.path.join(db_path, f"{backup_collection}.pkl")
    if not os.path.exists(backup_pkl_path):
        print(f"备份文件不存在: {backup_pkl_path}")
        return
    
    print(f"正在加载备份文件: {backup_pkl_path}")
    with open(backup_pkl_path, 'rb') as f:
        backup_data = pickle.load(f)
    
    backup_documents = backup_data.get('documents', [])
    backup_metadatas = backup_data.get('metadatas', [])
    backup_ids = backup_data.get('ids', [])
    backup_embeddings = backup_data.get('embeddings', [])
    
    print(f"备份数据: {len(backup_documents)} 个文档")
    
    # 加载主数据
    main_pkl_path = os.path.join(db_path, f"{main_collection}.pkl")
    if os.path.exists(main_pkl_path):
        print(f"正在加载主文件: {main_pkl_path}")
        with open(main_pkl_path, 'rb') as f:
            main_data = pickle.load(f)
        
        main_documents = main_data.get('documents', [])
        main_metadatas = main_data.get('metadatas', [])
        main_ids = main_data.get('ids', [])
        main_embeddings = main_data.get('embeddings', [])
        
        print(f"主数据: {len(main_documents)} 个文档")
    else:
        print("主文件不存在，将创建新的主文件")
        main_documents = []
        main_metadatas = []
        main_ids = []
        main_embeddings = []
    
    # 合并数据
    print("正在合并数据...")
    
    # 生成新的ID，避免冲突
    current_count = len(main_documents)
    new_ids = [f"doc_{current_count + i}" for i in range(len(backup_documents))]
    
    # 追加数据
    main_documents.extend(backup_documents)
    main_metadatas.extend(backup_metadatas)
    main_ids.extend(new_ids)
    main_embeddings.extend(backup_embeddings)
    
    print(f"合并后: {len(main_documents)} 个文档")
    
    # 保存合并后的数据
    main_data = {
        'documents': main_documents,
        'metadatas': main_metadatas,
        'ids': main_ids,
        'embeddings': main_embeddings,
        'collection_name': main_collection,
        'embedding_model': backup_data.get('embedding_model', 'BAAI/bge-m3')
    }
    
    print(f"正在保存到主文件: {main_pkl_path}")
    with open(main_pkl_path, 'wb') as f:
        pickle.dump(main_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    # 更新主集合元数据
    main_metadata_path = os.path.join(db_path, "main_metadata.json")
    with open(main_metadata_path, 'r', encoding='utf-8') as f:
        main_metadata = json.load(f)
    
    main_metadata['document_count'] = len(main_documents)
    
    with open(main_metadata_path, 'w', encoding='utf-8') as f:
        json.dump(main_metadata, f, ensure_ascii=False, indent=2)
    
    print(f"已更新主集合元数据，新的文档数: {len(main_documents)}")
    
    # 重建FAISS索引
    print("正在重建FAISS索引...")
    main_store = MemoryVectorStore(
        db_path=db_path,
        collection_name=main_collection,
        embedding_model=main_metadata['embedding_model'],
        use_faiss=True
    )
    
    # 验证结果
    final_stats = main_store.get_collection_stats()
    print(f"恢复完成！主集合最终文档数: {final_stats['document_count']}")


if __name__ == "__main__":
    restore_from_backup_pickle()
