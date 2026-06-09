import os
import sys
import json
import pdfplumber
import numpy as np
from datetime import datetime
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from core.memory_vector_store import MemoryVectorStore
from core.vector_db_manager import VectorDBManager

class CoursewareImporter:
    """课件导入器
    
    将PDF课件转换为向量数据库
    支持动态分块大小
    """
    
    def __init__(self, pdf_dir: str = "./课件",
                 db_path: str = "./memory_db",
                 collection_name: str = "database_course",
                 embedding_model: str = "BAAI/bge-m3",  # 多语言模型
                 chunk_size: int = 250,
                 chunk_overlap: int = 20):
        self.pdf_dir = pdf_dir
        self.db_path = db_path
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.vector_store = None
        self.processed_files = []
        self.total_chunks = 0
    
    def initialize_vector_store(self):
        """初始化向量存储"""
        print(f"\n初始化向量存储...")
        print(f"- 数据库路径: {self.db_path}")
        print(f"- 集合名称: {self.collection_name}")
        print(f"- 嵌入模型: {self.embedding_model}")
        
        try:
            self.vector_store = MemoryVectorStore(
                db_path=self.db_path,
                collection_name=self.collection_name,
                embedding_model=self.embedding_model
            )
            print("✅ 向量存储初始化成功")
            return True
        except Exception as e:
            print(f"❌ 向量存储初始化失败: {e}")
            return False
    
    def get_pdf_files(self):
        """获取所有PDF文件"""
        pdf_files = []
        
        if not os.path.exists(self.pdf_dir):
            print(f"❌ 课件目录不存在: {self.pdf_dir}")
            return pdf_files
        
        for root, dirs, files in os.walk(self.pdf_dir):
            for file in files:
                if file.lower().endswith('.pdf'):
                    pdf_path = os.path.join(root, file)
                    pdf_files.append(pdf_path)
        
        print(f"\n找到 {len(pdf_files)} 个PDF文件:")
        for pdf_file in pdf_files:
            print(f"- {os.path.basename(pdf_file)}")
        
        return pdf_files
    
    def extract_text_from_pdf(self, pdf_path):
        """从PDF提取文本"""
        try:
            text_chunks = []
            page_count = 0
            
            with pdfplumber.open(pdf_path) as pdf:
                page_count = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        # 清理文本
                        text = text.replace('\n', ' ').strip()
                        if text:
                            text_chunks.append((page_num, text))
            
            return text_chunks, page_count
        except Exception as e:
            print(f"❌ 处理PDF文件失败 {pdf_path}: {e}")
            return [], 0
    
    def split_text_into_chunks(self, text, page_num):
        """将文本分割为块"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            
            # 尝试在句子边界分割
            if end < text_length:
                # 找最后一个句号、问号或感叹号
                punctuation_end = text.rfind('.', start, end)
                if punctuation_end >= start:
                    end = punctuation_end + 1
                else:
                    # 找最后一个空格
                    space_end = text.rfind(' ', start, end)
                    if space_end >= start:
                        end = space_end
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append((page_num, chunk))
            
            start = end - self.chunk_overlap
        
        return chunks
    
    def process_pdf_file(self, pdf_path):
        """处理单个PDF文件"""
        print(f"\n处理: {os.path.basename(pdf_path)}")
        
        # 提取文本
        text_chunks, page_count = self.extract_text_from_pdf(pdf_path)
        if not text_chunks:
            print("❌ 未提取到文本")
            return False
        
        print(f"✅ 提取到 {page_count} 页，{len(text_chunks)} 个文本块")
        
        # 分割文本为更小的块
        all_chunks = []
        for page_num, text in text_chunks:
            page_chunks = self.split_text_into_chunks(text, page_num)
            all_chunks.extend(page_chunks)
        
        print(f"✅ 分割为 {len(all_chunks)} 个向量块")
        
        # 添加到向量存储
        documents = []
        metadatas = []
        
        for page_num, chunk in all_chunks:
            # 提取章节信息
            chapter = self._extract_chapter(pdf_path)
            
            metadata = {
                'source': os.path.basename(pdf_path),
                'file_path': pdf_path,
                'file_type': '.pdf',
                'type': 'document',
                'category': '文档',
                'course': '数据库系统',
                'upload_time': str(datetime.now().timestamp()),
                'total_pages': page_count,
                'page_number': page_num,
                'keywords': self._extract_keywords(chunk),
                'chunk_index': len(documents),
                'total_chunks': len(all_chunks),
                'chapter': chapter
            }
            
            documents.append(chunk)
            metadatas.append(metadata)
        
        if documents:
            success = self.vector_store.add_documents(documents, metadatas)
            if success:
                print(f"✅ 成功添加 {len(documents)} 个向量")
                self.total_chunks += len(documents)
                self.processed_files.append({
                    'file': os.path.basename(pdf_path),
                    'pages': page_count,
                    'chunks': len(documents)
                })
                return True
            else:
                print("❌ 添加向量失败")
                return False
        else:
            print("❌ 没有可添加的文本块")
            return False
    
    def _extract_chapter(self, pdf_path):
        """提取章节信息"""
        filename = os.path.basename(pdf_path)
        import re
        
        # 从文件名提取章节号
        chapter_match = re.search(r'Chapter\+?(\d+)', filename, re.IGNORECASE)
        if chapter_match:
            return int(chapter_match.group(1))
        
        return 0
    
    def _extract_keywords(self, text):
        """提取关键词"""
        import re
        
        # 简单的关键词提取
        words = re.findall(r'\b\w{3,15}\b', text)
        keywords = list(set([word.lower() for word in words if len(word) >= 3]))
        
        return ','.join(keywords[:10])
    
    def run(self):
        """执行导入"""
        print("=" * 80)
        print("开始导入PDF课件到向量数据库")
        print("=" * 80)
        
        # 初始化向量存储
        if not self.initialize_vector_store():
            return False
        
        # 获取PDF文件
        pdf_files = self.get_pdf_files()
        if not pdf_files:
            return False
        
        # 处理每个PDF文件
        success_count = 0
        failed_count = 0
        
        for pdf_file in pdf_files:
            if self.process_pdf_file(pdf_file):
                success_count += 1
            else:
                failed_count += 1
        
        # 保存向量数据库
        if hasattr(self.vector_store, 'save'):
            self.vector_store.save()
        
        # 生成报告
        print("\n" + "=" * 80)
        print("导入报告")
        print("=" * 80)
        print(f"成功处理: {success_count} 个文件")
        print(f"失败处理: {failed_count} 个文件")
        print(f"总向量块数: {self.total_chunks}")
        print(f"\n处理的文件:")
        for file_info in self.processed_files:
            print(f"- {file_info['file']}: {file_info['pages']}页, {file_info['chunks']}块")
        
        print("\n" + "=" * 80)
        print("导入完成！")
        print("=" * 80)
        
        return success_count > 0

def main():
    """主函数"""
    # 配置
    pdf_dir = os.path.join(os.path.dirname(__file__), "课件")
    db_path = os.path.join(os.path.dirname(__file__), "memory_db")
    
    # 支持命令行参数
    if len(sys.argv) > 1:
        pdf_dir = sys.argv[1]
    
    if len(sys.argv) > 2:
        db_path = sys.argv[2]
    
    # 动态分块大小测试
    test_chunk_sizes = [200, 250, 300]
    best_chunk_size = 250
    best_performance = 0
    
    print("\n" + "=" * 80)
    print("测试动态分块大小")
    print("=" * 80)
    
    for chunk_size in test_chunk_sizes:
        print(f"\n测试分块大小: {chunk_size}")
        
        importer = CoursewareImporter(
            pdf_dir=pdf_dir,
            db_path=db_path,
            embedding_model="BAAI/bge-m3",
            chunk_size=chunk_size,
            chunk_overlap=chunk_size // 10
        )
        
        # 只测试一个文件
        if importer.initialize_vector_store():
            pdf_files = importer.get_pdf_files()
            if pdf_files:
                # 测试第一个文件
                test_file = pdf_files[0]
                text_chunks, _ = importer.extract_text_from_pdf(test_file)
                
                if text_chunks:
                    all_chunks = []
                    for page_num, text in text_chunks[:2]:  # 只测试前2页
                        page_chunks = importer.split_text_into_chunks(text, page_num)
                        all_chunks.extend(page_chunks)
                    
                    print(f"  分块数量: {len(all_chunks)}")
                    print(f"  平均块大小: {sum(len(chunk) for _, chunk in all_chunks) / len(all_chunks):.1f}")
                    
                    # 简单性能评估
                    performance = len(all_chunks) * (1.0 / chunk_size)
                    if performance > best_performance:
                        best_performance = performance
                        best_chunk_size = chunk_size
        
        # 清理测试文件
        if os.path.exists(db_path):
            import shutil
            shutil.rmtree(db_path)
    
    print(f"\n最佳分块大小: {best_chunk_size}")
    
    # 使用最佳分块大小执行完整导入
    print("\n" + "=" * 80)
    print(f"使用分块大小 {best_chunk_size} 执行完整导入")
    print("=" * 80)
    
    final_importer = CoursewareImporter(
        pdf_dir=pdf_dir,
        db_path=db_path,
        embedding_model="BAAI/bge-m3",
        chunk_size=best_chunk_size,
        chunk_overlap=best_chunk_size // 10
    )
    
    final_importer.run()

if __name__ == "__main__":
    main()
