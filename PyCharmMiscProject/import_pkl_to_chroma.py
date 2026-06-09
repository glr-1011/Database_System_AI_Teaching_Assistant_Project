"""
将pkl文件中的数据导入到ChromaDB

用法: python import_pkl_to_chroma.py
"""
import os
import sys
import pickle

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.database.dual_vector_db_manager import DualVectorDBManager

def load_pkl_data(pkl_path):
    """从pkl文件加载数据"""
    if not os.path.exists(pkl_path):
        print(f"[ERROR] 文件不存在: {pkl_path}")
        return None
    
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        print(f"[INFO] 成功从 {pkl_path} 加载数据")
        return data
    except Exception as e:
        print(f"[ERROR] 加载pkl文件失败: {e}")
        return None

def main():
    print("=" * 80)
    print("将pkl文件数据导入到ChromaDB")
    print("=" * 80)
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    chroma_db_path = os.path.join(project_root, "chroma_db")
    
    # pkl文件路径
    main_pkl_path = os.path.join(chroma_db_path, "main.pkl")
    backup_pkl_path = os.path.join(chroma_db_path, "backup.pkl")
    
    # 加载pkl数据
    main_data = load_pkl_data(main_pkl_path)
    backup_data = load_pkl_data(backup_pkl_path)
    
    if main_data is None and backup_data is None:
        print("[ERROR] 没有找到任何pkl数据文件")
        sys.exit(1)
    
    # 初始化ChromaDB（使用真实的ChromaDB存储）
    print("\n[INFO] 初始化ChromaDB...")
    vector_store = DualVectorDBManager(
        db_path=chroma_db_path,
        use_memory_store=False  # 使用真实的ChromaDB
    )
    
    # 导入主数据库数据
    if main_data:
        print("\n[INFO] 导入主数据库数据...")
        documents = main_data.get('documents', [])
        metadatas = main_data.get('metadatas', [])
        ids = main_data.get('ids', [])
        
        if documents and len(documents) > 0:
            print(f"[INFO] 准备导入 {len(documents)} 个文档")
            
            # 使用主数据库添加文档
            success = vector_store.main_db.add_documents(documents, metadatas, ids)
            if success:
                print(f"[OK] 成功导入主数据库")
            else:
                print(f"[ERROR] 导入主数据库失败")
    
    # 导入备份数据库数据
    if backup_data:
        print("\n[INFO] 导入备份数据库数据...")
        documents = backup_data.get('documents', [])
        metadatas = backup_data.get('metadatas', [])
        ids = backup_data.get('ids', [])
        
        if documents and len(documents) > 0:
            print(f"[INFO] 准备导入 {len(documents)} 个文档")
            
            # 使用备份数据库添加文档
            success = vector_store.backup_db.add_documents(documents, metadatas, ids)
            if success:
                print(f"[OK] 成功导入备份数据库")
            else:
                print(f"[ERROR] 导入备份数据库失败")
    
    # 打印统计信息
    print("\n" + "=" * 80)
    print("导入完成")
    print("=" * 80)
    
    stats = vector_store.get_stats()
    print(f"主数据库文档数: {stats['main_database']['total_documents']}")
    print(f"备份数据库文档数: {stats['backup_database']['total_documents']}")
    
    print("\n[OK] 数据导入完成！")

if __name__ == "__main__":
    main()
