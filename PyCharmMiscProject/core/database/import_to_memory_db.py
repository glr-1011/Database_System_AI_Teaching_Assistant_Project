import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.document.document_processor import DocumentProcessor
from core.database.memory_vector_store import MemoryVectorStore

print("="*80)
print("导入课件数据到MemoryVectorStore")
print("="*80)

courseware_dir = r"C:\Users\churi\OneDrive\Desktop\北京交通大学\大创\frontend\courseware"
course_name = "数据库系统"
db_path = r"C:\Users\churi\OneDrive\Desktop\北京交通大学\大创\PyCharmMiscProject\memory_db"
collection_name = "database_course"

if not os.path.exists(courseware_dir):
    print(f"[ERROR] 课件目录不存在: {courseware_dir}")
    sys.exit(1)

doc_processor = DocumentProcessor(chunk_size=150, chunk_overlap=30)

print("初始化MemoryVectorStore...")
vector_store = MemoryVectorStore(
    db_path=db_path,
    collection_name=collection_name,
    embedding_model="BAAI/bge-m3",
    auto_save=True
)

pdf_files = doc_processor.get_pdf_files_from_directory(courseware_dir)

if not pdf_files:
    print(f"[ERROR] 在目录 {courseware_dir} 中未找到PDF文件")
    sys.exit(1)

print(f"找到 {len(pdf_files)} 个PDF文件")
print("-"*80)

results = []
success_count = 0
failed_count = 0
total_chunks = 0

for pdf_path in pdf_files:
    try:
        print(f"\n处理: {os.path.basename(pdf_path)}")
        
        processed = doc_processor.process_pdf(pdf_path, course_name)
        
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
            results.append({
                'filename': processed['filename'],
                'status': 'success',
                'total_chunks': len(documents)
            })
            
            success_count += 1
            total_chunks += len(documents)
            print(f"[OK] 成功导入 {len(documents)} 个分块")
        else:
            raise Exception("添加文档失败")
        
    except Exception as e:
        print(f"[ERROR] 导入失败: {str(e)}")
        import traceback
        traceback.print_exc()
        results.append({
            'filename': os.path.basename(pdf_path),
            'status': 'failed',
            'error': str(e)
        })
        failed_count += 1

print("\n" + "="*80)
print("导入完成")
print("="*80)
print(f"总文件数: {len(pdf_files)}")
print(f"成功: {success_count}")
print(f"失败: {failed_count}")
print(f"总分块数: {total_chunks}")

print(f"\n数据库路径: {db_path}")
print(f"集合名称: {collection_name}")

print("\n[OK] 数据导入完成！")
