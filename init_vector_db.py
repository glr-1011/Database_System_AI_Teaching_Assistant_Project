import os
import sys
import numpy as np
import json
import pdfplumber
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from core.database.vector_store import VectorStore
from core.database.vector_db_manager import VectorDBManager


class CoursewareImporter:
    """课件导入器
    
    将PDF课件转换为向量数据库
    """
    
    def __init__(self, pdf_dir: str = "./课件",
                 db_path: str = "./chroma_db",
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-large-zh",
                 use_default_embedding: bool = True):
        self.pdf_dir = pdf_dir
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        
        self.vector_db_manager = VectorDBManager(
            db_path=db_path,
            collection_name=collection_name,
            embedding_model=embedding_model,
            use_default_embedding=use_default_embedding
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> list:
        """从PDF提取文本
        
        Args:
            pdf_path: PDF文件路径
        
        Returns:
            文本块列表，每个块包含文本和页码
        """
        text_chunks = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text()
                    if text and text.strip():
                        text_chunks.append({
                            'text': text.strip(),
                            'page': page_num
                        })
        except Exception as e:
            print(f"提取PDF文本时出错 {pdf_path}: {e}")
        
        return text_chunks
    
    def chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> list:
        """将文本分块
        
        Args:
            text: 输入文本
            chunk_size: 每块大小
            overlap: 重叠大小
        
        Returns:
            文本块列表
        """
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            
            if chunk.strip():
                chunks.append(chunk.strip())
            
            start = end - overlap
        
        return chunks
    
    def extract_chapter_info(self, filename: str) -> dict:
        """从文件名提取章节信息
        
        Args:
            filename: 文件名
        
        Returns:
            章节信息字典
        """
        chapter_info = {
            'chapter': 0,
            'title': '未知章节'
        }
        
        if 'Chapter' in filename or 'chapter' in filename:
            parts = filename.replace('Chapter', '').replace('chapter', '').split('+')
            if parts:
                try:
                    chapter_info['chapter'] = int(parts[0].strip())
                except:
                    pass
                
                if len(parts) > 1:
                    chapter_info['title'] = parts[1].strip().replace('(', '').replace(')', '')
        
        return chapter_info
    
    def import_pdf(self, pdf_path: str, chunk_size: int = 500, overlap: int = 50) -> int:
        """导入单个PDF文件
        
        Args:
            pdf_path: PDF文件路径
            chunk_size: 分块大小
            overlap: 重叠大小
        
        Returns:
            导入的文本块数量
        """
        print(f"\n正在处理: {pdf_path}")
        
        filename = os.path.basename(pdf_path)
        chapter_info = self.extract_chapter_info(filename)
        
        text_chunks_with_pages = self.extract_text_from_pdf(pdf_path)
        
        all_chunks = []
        metadatas = []
        
        for chunk_info in text_chunks_with_pages:
            text = chunk_info['text']
            page = chunk_info['page']
            
            chunks = self.chunk_text(text, chunk_size, overlap)
            
            for chunk in chunks:
                all_chunks.append(chunk)
                metadatas.append({
                    'source': filename,
                    'chapter': chapter_info['chapter'],
                    'title': chapter_info['title'],
                    'page': page,
                    'type': 'courseware'
                })
        
        if all_chunks:
            success = self.vector_db_manager.add_documents(all_chunks, metadatas)
            if success:
                print(f"  ✓ 成功导入 {len(all_chunks)} 个文本块")
                return len(all_chunks)
            else:
                print(f"  ✗ 导入失败")
                return 0
        
        return 0
    
    def import_all_pdfs(self, chunk_size: int = 500, overlap: int = 50) -> dict:
        """导入所有PDF文件
        
        Args:
            chunk_size: 分块大小
            overlap: 重叠大小
        
        Returns:
            导入统计信息
        """
        if not os.path.exists(self.pdf_dir):
            print(f"错误: 课件目录不存在: {self.pdf_dir}")
            return {'total': 0, 'files': 0}
        
        pdf_files = list(Path(self.pdf_dir).glob("*.pdf"))
        
        if not pdf_files:
            print(f"错误: 课件目录中没有PDF文件: {self.pdf_dir}")
            return {'total': 0, 'files': 0}
        
        print(f"找到 {len(pdf_files)} 个PDF文件")
        print("=" * 60)
        
        total_chunks = 0
        success_files = 0
        
        for pdf_file in pdf_files:
            chunks = self.import_pdf(str(pdf_file), chunk_size, overlap)
            total_chunks += chunks
            if chunks > 0:
                success_files += 1
        
        print("\n" + "=" * 60)
        print(f"导入完成！")
        print(f"  成功导入文件: {success_files}/{len(pdf_files)}")
        print(f"  总文本块数: {total_chunks}")
        print("=" * 60)
        
        return {
            'total': total_chunks,
            'files': success_files,
            'total_files': len(pdf_files)
        }
    
    def get_stats(self) -> dict:
        """获取向量数据库统计信息"""
        return self.vector_db_manager.get_stats()
    
    def clear_database(self):
        """清空数据库"""
        print("正在清空向量数据库...")
        success = self.vector_db_manager.clear_all()
        if success:
            print("✓ 数据库已清空")
        else:
            print("✗ 清空失败")
        return success


def main():
    """主函数"""
    print("=" * 60)
    print("数据库课程课件导入工具")
    print("=" * 60)
    
    pdf_dir = os.path.join(os.path.dirname(__file__), "课件")
    db_path = os.path.join(os.path.dirname(__file__), "chroma_db")
    
    print(f"\n课件目录: {pdf_dir}")
    print(f"数据库路径: {db_path}")
    
    importer = CoursewareImporter(
        pdf_dir=pdf_dir,
        db_path=db_path,
        collection_name="database_course",
        embedding_model="BAAI/bge-large-zh"
    )
    
    choice = input("\n请选择操作:\n1. 导入所有PDF课件\n2. 查看数据库统计\n3. 清空数据库\n4. 退出\n\n请输入选项 (1-4): ")
    
    if choice == "1":
        chunk_size = input("请输入分块大小 (默认500): ")
        chunk_size = int(chunk_size) if chunk_size else 500
        
        overlap = input("请输入重叠大小 (默认50): ")
        overlap = int(overlap) if overlap else 50
        
        stats = importer.import_all_pdfs(chunk_size, overlap)
        
        print("\n当前数据库统计:")
        final_stats = importer.get_stats()
        print(json.dumps(final_stats, ensure_ascii=False, indent=2))
    
    elif choice == "2":
        stats = importer.get_stats()
        print("\n数据库统计:")
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    
    elif choice == "3":
        confirm = input("确认要清空数据库吗？(yes/no): ")
        if confirm.lower() == "yes":
            importer.clear_database()
        else:
            print("操作已取消")
    
    elif choice == "4":
        print("退出程序")
    
    else:
        print("无效选项")


if __name__ == "__main__":
    main()
