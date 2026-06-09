"""将MemoryVectorStore数据迁移到ChromaDB"""
import os
import pickle
import sys
import chromadb
from chromadb.utils import embedding_functions

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def load_memory_store(db_path, collection_name):
    """从.pkl文件加载MemoryVectorStore数据"""
    pkl_path = os.path.join(db_path, f"{collection_name}.pkl")
    metadata_path = os.path.join(db_path, f"{collection_name}_metadata.json")
    
    documents = []
    metadatas = []
    ids = []
    
    if os.path.exists(pkl_path):
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
                documents = data.get('documents', [])
                metadatas = data.get('metadatas', [])
                ids = data.get('ids', [])
            print(f"成功从 {pkl_path} 加载 {len(documents)} 个文档")
        except Exception as e:
            print(f"加载 {pkl_path} 失败: {e}")
    
    # 如果没有从pkl加载到数据，尝试从目录结构加载
    if not documents:
        data_dir = os.path.join(db_path, collection_name)
        if os.path.exists(data_dir):
            try:
                for filename in os.listdir(data_dir):
                    if filename.endswith('.txt'):
                        file_path = os.path.join(data_dir, filename)
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                            documents.append(content)
                            metadatas.append({'source': filename})
                            ids.append(filename.replace('.txt', ''))
                print(f"从 {data_dir} 加载 {len(documents)} 个文档")
            except Exception as e:
                print(f"从目录加载失败: {e}")
    
    return documents, metadatas, ids

def migrate_collection(db_path, collection_name, embedding_model='BAAI/bge-large-zh'):
    """迁移单个集合"""
    print(f"\n=== 迁移集合: {collection_name} ===")
    print(f"使用嵌入模型: {embedding_model}")
    
    # 加载MemoryVectorStore数据
    documents, metadatas, ids = load_memory_store(db_path, collection_name)
    
    if not documents:
        print(f"没有找到 {collection_name} 的数据")
        return False
    
    # 创建ChromaDB客户端
    client = chromadb.PersistentClient(path=db_path)
    
    # 获取或创建集合
    try:
        # 尝试删除现有集合（如果存在）
        client.delete_collection(collection_name)
        print(f"已删除旧的 {collection_name} 集合")
    except:
        pass
    
    # 使用本地缓存的模型路径
    local_model_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..',
        'model_cache',
        embedding_model.replace('/', '_')
    )
    if os.path.exists(local_model_path):
        print(f"使用本地模型路径: {local_model_path}")
        model_to_use = local_model_path
    else:
        print(f"本地模型路径不存在，使用远程模型: {embedding_model}")
        model_to_use = embedding_model
    
    # 创建嵌入函数
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=model_to_use
    )
    
    # 创建集合并使用指定的嵌入模型
    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_func
    )
    
    # 清理metadata中的空列表或空值
    cleaned_metadatas = []
    for meta in metadatas:
        cleaned_meta = {}
        for key, value in (meta or {}).items():
            # 过滤空列表、空字符串、None
            if isinstance(value, list):
                if value:  # 非空列表保留
                    cleaned_meta[key] = [str(item) for item in value]
            elif isinstance(value, str):
                if value.strip():  # 非空字符串保留
                    cleaned_meta[key] = value.strip()
            elif value is not None:
                cleaned_meta[key] = value
        cleaned_metadatas.append(cleaned_meta)
    metadatas = cleaned_metadatas
    
    # 添加文档
    print(f"正在添加 {len(documents)} 个文档到 ChromaDB...")
    batch_size = 50  # 使用更小的批次大小
    total_batches = (len(documents) + batch_size - 1) // batch_size
    
    for i in range(0, len(documents), batch_size):
        batch_docs = documents[i:i+batch_size]
        batch_metas = metadatas[i:i+batch_size]
        batch_ids = ids[i:i+batch_size]
        
        # 确保ids是字符串
        batch_ids = [str(id) for id in batch_ids]
        
        print(f"正在添加批次 {i//batch_size + 1}/{total_batches}...")
        collection.add(
            documents=batch_docs,
            metadatas=batch_metas,
            ids=batch_ids
        )
        print(f"批次 {i//batch_size + 1}/{total_batches} 添加完成")
    
    # 验证迁移结果
    result = collection.get()
    print(f"迁移完成！ChromaDB中 {collection_name} 集合有 {len(result['ids'])} 个文档")
    
    return True

def main():
    """主函数"""
    db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'chroma_db')
    print(f"数据库路径: {db_path}")
    
    if not os.path.exists(db_path):
        print(f"错误: 路径不存在 {db_path}")
        return
    
    # 迁移main集合
    migrate_collection(db_path, 'main')
    
    # 迁移backup集合
    migrate_collection(db_path, 'backup')
    
    print("\n=== 迁移完成 ===")
    
    # 验证最终结果
    client = chromadb.PersistentClient(path=db_path)
    collections = client.list_collections()
    print(f"\nChromaDB中共有 {len(collections)} 个集合:")
    for coll in collections:
        print(f"  - {coll.name}: {coll.count()} 个文档")

if __name__ == "__main__":
    main()
