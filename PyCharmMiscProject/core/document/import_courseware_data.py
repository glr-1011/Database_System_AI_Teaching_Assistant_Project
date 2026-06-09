import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core.document.document_processor import DocumentProcessor
from core.database.vector_db_manager import VectorDBManager

print("="*80)
print("导入课件数据到向量数据库")
print("="*80)

base_dir = os.path.dirname(os.path.abspath(__file__))
courseware_dir = r"C:\Users\churi\OneDrive\Desktop\北京交通大学\大创\frontend\courseware"
course_name = "数据库系统"

if not os.path.exists(courseware_dir):
    print(f"❌ 课件目录不存在: {courseware_dir}")
    sys.exit(1)

doc_processor = DocumentProcessor(chunk_size=180, chunk_overlap=30)
vector_db = VectorDBManager(use_default_embedding=False)

pdf_files = doc_processor.get_pdf_files_from_directory(courseware_dir)

if not pdf_files:
    print(f"❌ 在目录 {courseware_dir} 中未找到PDF文件")
    sys.exit(1)

print(f"找到 {len(pdf_files)} 个PDF文件")
print("-"*80)

results = []
success_count = 0
failed_count = 0

for pdf_path in pdf_files:
    try:
        print(f"\n处理: {os.path.basename(pdf_path)}")
        
        processed = doc_processor.process_pdf(pdf_path, course_name)
        
        doc_id = vector_db.add_document(
            filename=processed['filename'],
            file_path=processed['file_path'],
            chunks=processed['chunks'],
            metadata=processed['metadata']
        )
        
        results.append({
            'filename': processed['filename'],
            'status': 'success',
            'doc_id': doc_id,
            'total_chunks': processed['total_chunks']
        })
        
        success_count += 1
        print(f"✅ 成功导入 {processed['total_chunks']} 个分块")
        
    except Exception as e:
        print(f"❌ 导入失败: {str(e)}")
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

stats = vector_db.get_stats()
print(f"\n当前数据库统计:")
print(f"  文档总数: {stats['total_documents']}")
print(f"  分块总数: {stats['total_chunks']}")
print(f"  课程数: {stats['total_courses']}")

print("\n✅ 数据导入完成！")
