import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.document.document_processor import DocumentProcessor
from core.database.vector_db_manager import VectorDBManager


def import_pdf_to_vector_db(pdf_directory, collection_name="database_course", model_name="BAAI/bge-m3"):
    """将PDF文件引入向量数据库
    
    Args:
        pdf_directory: PDF文件目录
        collection_name: 向量数据库集合名称
        model_name: 嵌入模型名称
    """
    print("=" * 60)
    print("PDF文件导入向量数据库程序")
    print("=" * 60)
    
    # 1. 初始化文档处理器
    processor = DocumentProcessor()
    
    # 2. 获取目录中的所有PDF文件
    pdf_files = processor.get_pdf_files_from_directory(pdf_directory)
    print(f"找到 {len(pdf_files)} 个PDF文件")
    
    if not pdf_files:
        print("未找到PDF文件，程序退出")
        return False
    
    # 3. 初始化向量数据库管理器（使用内存存储避免SQLite版本问题）
    vector_db = VectorDBManager(
        db_path="./chroma_db",
        collection_name=collection_name,
        embedding_model=model_name,
        use_default_embedding=False,
        use_memory_store=True
    )
    
    # 4. 处理每个PDF文件
    success_count = 0
    failed_count = 0
    
    for pdf_file in pdf_files:
        print(f"\n处理文件: {os.path.basename(pdf_file)}")
        
        try:
            # 5. 处理PDF文件
            result = processor.process_pdf(pdf_file, "数据库系统")
            
            if result['status'] == 'success':
                # 6. 添加到向量数据库
                doc_id = vector_db.add_document(
                    filename=result['filename'],
                    file_path=result['file_path'],
                    chunks=result['chunks'],
                    metadata=result['metadata']
                )
                
                print(f"成功导入 {result['total_chunks']} 个分块")
                success_count += 1
            else:
                print(f"处理失败: {result.get('error', '未知错误')}")
                failed_count += 1
                
        except Exception as e:
            print(f"处理文件 {pdf_file} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            failed_count += 1
            continue
    
    # 10. 验证数据库状态
    print("\n" + "=" * 60)
    print("验证数据库状态")
    print("=" * 60)
    
    try:
        stats = vector_db.get_stats()
        print(f"数据库中共有 {stats['total_chunks']} 条数据")
        print(f"成功导入: {success_count} 个文件")
        print(f"失败: {failed_count} 个文件")
        print("\n导入完成！")
        return True
    except Exception as e:
        print(f"验证数据库时出错: {str(e)}")
        return False


def import_courseware(directory, db_manager):
    """导入课件到指定的数据库管理器
    
    Args:
        directory: 课件目录
        db_manager: 数据库管理器实例（支持VectorDBManager或DualVectorDBManager）
        
    Returns:
        成功导入的文件列表
    """
    print("=" * 60)
    print("导入课件到向量数据库")
    print("=" * 60)
    
    # 1. 初始化文档处理器
    processor = DocumentProcessor()
    
    # 2. 获取目录中的所有PDF文件
    pdf_files = processor.get_pdf_files_from_directory(directory)
    print(f"找到 {len(pdf_files)} 个PDF文件")
    
    if not pdf_files:
        print("未找到PDF文件")
        return []
    
    # 3. 处理每个PDF文件
    imported_files = []
    success_count = 0
    failed_count = 0
    
    for pdf_file in pdf_files:
        print(f"\n处理文件: {os.path.basename(pdf_file)}")
        
        try:
            # 4. 处理PDF文件
            result = processor.process_pdf(pdf_file, "数据库系统")
            
            if result['status'] == 'success':
                # 5. 添加到向量数据库
                doc_id = db_manager.add_document(
                    filename=result['filename'],
                    file_path=result['file_path'],
                    chunks=result['chunks'],
                    metadata=result['metadata']
                )
                
                print(f"成功导入 {result['total_chunks']} 个分块")
                imported_files.append(os.path.basename(pdf_file))
                success_count += 1
            else:
                print(f"处理失败: {result.get('error', '未知错误')}")
                failed_count += 1
                
        except Exception as e:
            print(f"处理文件 {pdf_file} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            failed_count += 1
            continue
    
    # 6. 验证导入结果
    print("\n" + "=" * 60)
    print("导入结果")
    print("=" * 60)
    
    try:
        stats = db_manager.get_stats()
        if isinstance(stats, dict) and 'main_database' in stats:
            # DualVectorDBManager
            print(f"主数据库文档数: {stats['main_database']['total_documents']}")
            print(f"备份数据库文档数: {stats['backup_database']['total_documents']}")
        else:
            # VectorDBManager
            print(f"数据库文档数: {stats.get('total_chunks', 0)}")
        
        print(f"成功导入: {success_count} 个文件")
        print(f"失败: {failed_count} 个文件")
        print("\n导入完成！")
        
    except Exception as e:
        print(f"验证数据库时出错: {str(e)}")
    
    return imported_files


if __name__ == "__main__":
    # 指定PDF目录路径
    pdf_directory = r"c:\Users\churi\OneDrive\Desktop\北京交通大学\大创\材料\基础材料\课件pdf版\课件\无页眉版"
    
    # 执行导入
    success = import_pdf_to_vector_db(pdf_directory)
    
    # 退出程序
    sys.exit(0 if success else 1)
