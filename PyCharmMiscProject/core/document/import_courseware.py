import os
import sys
from typing import Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.document.document_processor import DocumentProcessor
from core.database.vector_db_manager import VectorDBManager


class CoursewareImporter:
    """课件导入器
    
    负责将课件文件夹中的PDF文件导入向量数据库
    """
    
    def __init__(self, 
                 courseware_dir: str = "./课件",
                 course_name: str = "数据库系统",
                 use_default_embedding: bool = False,
                 use_dynamic_chunking: bool = True,
                 embedding_model: str = "BAAI/bge-m3",
                 use_memory_store: bool = False):
        self.courseware_dir = courseware_dir
        self.course_name = course_name
        self.use_dynamic_chunking = use_dynamic_chunking
        
        # 改进：使用动态分块或固定分块
        if use_dynamic_chunking:
            # 动态分块：块大小会在300-800之间根据内容调整
            self.doc_processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
        else:
            # 固定分块
            self.doc_processor = DocumentProcessor(chunk_size=250, chunk_overlap=20)
        
        self.vector_db = VectorDBManager(
            use_default_embedding=use_default_embedding,
            embedding_model=embedding_model,
            use_memory_store=use_memory_store
        )
    
    def import_all(self) -> Dict[str, Any]:
        """导入所有课件
        
        Returns:
            导入结果统计
        """
        print("=" * 60)
        print("开始导入课件到向量数据库")
        print("=" * 60)
        
        if not os.path.exists(self.courseware_dir):
            raise FileNotFoundError(f"课件目录不存在: {self.courseware_dir}")
        
        pdf_files = self.doc_processor.get_pdf_files_from_directory(self.courseware_dir)
        
        if not pdf_files:
            print(f"⚠ 在目录 {self.courseware_dir} 中未找到PDF文件")
            return {
                'total_files': 0,
                'success_count': 0,
                'failed_count': 0,
                'results': []
            }
        
        print(f"找到 {len(pdf_files)} 个PDF文件")
        print("-" * 60)
        
        results = []
        success_count = 0
        failed_count = 0
        
        for pdf_path in pdf_files:
            try:
                print(f"\n处理: {os.path.basename(pdf_path)}")
                
                # 使用动态分块处理PDF
                processed = self.doc_processor.process_pdf(
                    pdf_path, 
                    self.course_name,
                    use_dynamic_chunking=self.use_dynamic_chunking
                )
                
                doc_id = self.vector_db.add_document(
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
                
            except Exception as e:
                print(f"✗ 导入失败: {str(e)}")
                results.append({
                    'filename': os.path.basename(pdf_path),
                    'status': 'failed',
                    'error': str(e)
                })
                failed_count += 1
        
        print("\n" + "=" * 60)
        print("导入完成")
        print("=" * 60)
        print(f"总文件数: {len(pdf_files)}")
        print(f"成功: {success_count}")
        print(f"失败: {failed_count}")
        
        stats = self.vector_db.get_stats()
        print(f"\n当前数据库统计:")
        print(f"  文档总数: {stats['total_documents']}")
        print(f"  分块总数: {stats['total_chunks']}")
        print(f"  课程数: {stats['total_courses']}")
        
        return {
            'total_files': len(pdf_files),
            'success_count': success_count,
            'failed_count': failed_count,
            'results': results
        }
    
    def import_single_file(self, pdf_path: str) -> Dict[str, Any]:
        """导入单个PDF文件
        
        Args:
            pdf_path: PDF文件路径
        
        Returns:
            导入结果
        """
        print("=" * 60)
        print(f"导入单个文件: {os.path.basename(pdf_path)}")
        print("=" * 60)
        
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"文件不存在: {pdf_path}")
        
        try:
            # 使用动态分块处理PDF
            processed = self.doc_processor.process_pdf(
                pdf_path, 
                self.course_name,
                use_dynamic_chunking=self.use_dynamic_chunking
            )
            
            doc_id = self.vector_db.add_document(
                filename=processed['filename'],
                file_path=processed['file_path'],
                chunks=processed['chunks'],
                metadata=processed['metadata']
            )
            
            print(f"✓ 导入成功")
            print(f"  文档ID: {doc_id}")
            print(f"  分块数: {processed['total_chunks']}")
            
            return {
                'status': 'success',
                'doc_id': doc_id,
                'filename': processed['filename'],
                'total_chunks': processed['total_chunks']
            }
        
        except Exception as e:
            print(f"✗ 导入失败: {str(e)}")
            return {
                'status': 'failed',
                'filename': os.path.basename(pdf_path),
                'error': str(e)
            }
    
    def check_existing_documents(self) -> list:
        """检查已导入的文档
        
        Returns:
            文档列表
        """
        print("=" * 60)
        print("检查已导入的文档")
        print("=" * 60)
        
        documents = self.vector_db.get_all_documents(self.course_name)
        
        if not documents:
            print("⚠ 数据库中暂无文档")
            return []
        
        print(f"找到 {len(documents)} 个文档:\n")
        
        for doc in documents:
            print(f"  - {doc['filename']}")
            print(f"    章节: {doc['chapter']}")
            print(f"    标题: {doc['title']}")
            print(f"    上传时间: {doc['upload_time']}")
            print(f"    状态: {doc['status']}")
            print()
        
        return documents


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='课件导入工具')
    parser.add_argument('--dir', type=str, default='./课件', help='课件目录路径')
    parser.add_argument('--file', type=str, help='单个PDF文件路径')
    parser.add_argument('--course', type=str, default='数据库系统', help='课程名称')
    parser.add_argument('--check', action='store_true', help='检查已导入的文档')
    parser.add_argument('--use-default-embedding', action='store_true', help='使用默认embedding函数')
    parser.add_argument('--dynamic-chunking', action='store_true', default=True, help='使用动态分块（默认启用）')
    parser.add_argument('--fixed-chunking', action='store_true', help='使用固定分块')
    parser.add_argument('--embedding-model', type=str, default='BAAI/bge-large-zh', help='嵌入模型路径')
    parser.add_argument('--use-memory-store', action='store_true', help='使用内存向量存储（不依赖ChromaDB）')
    
    args = parser.parse_args()
    
    # 确定是否使用动态分块
    use_dynamic = args.dynamic_chunking and not args.fixed_chunking
    
    try:
        importer = CoursewareImporter(
            courseware_dir=args.dir,
            course_name=args.course,
            use_default_embedding=args.use_default_embedding,
            use_dynamic_chunking=use_dynamic,
            embedding_model=args.embedding_model,
            use_memory_store=args.use_memory_store
        )
        
        print(f"分块模式: {'动态分块' if use_dynamic else '固定分块'}")
        print(f"嵌入模型: {args.embedding_model}")
        print(f"存储类型: {'MemoryVectorStore' if args.use_memory_store else 'ChromaDB'}")
        
        if args.check:
            importer.check_existing_documents()
        
        elif args.file:
            result = importer.import_single_file(args.file)
            
            if result['status'] == 'success':
                print(f"\n✓ 文件导入成功: {result['filename']}")
            else:
                print(f"\n✗ 文件导入失败: {result['error']}")
        
        else:
            result = importer.import_all()
            
            if result['failed_count'] == 0:
                print(f"\n✓ 所有文件导入成功！")
            else:
                print(f"\n⚠ 有 {result['failed_count']} 个文件导入失败")
    
    except Exception as e:
        print(f"✗ 错误: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
