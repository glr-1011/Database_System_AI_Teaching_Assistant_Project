#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
重新构建双向量数据库

使用BAAI/bge-m3作为主模型，BAAI/bge-large-zh作为备份模型
统一存储所有文档，不分成多个集合

数据来源：
- /材料/基础材料/课件pdf版/课件/无页眉版
- /课件
"""

import os
import sys
import shutil
import re
from pathlib import Path
from typing import List, Dict, Set

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from core.database.dual_vector_db_manager import DualVectorDBManager
from core.document.document_processor import DocumentProcessor


class DualDBBuilder:
    """双向量数据库构建器"""

    def __init__(self, db_path: str = "./chroma_db"):
        """
        初始化双向量数据库构建器

        Args:
            db_path: 数据库存储路径
        """
        self.db_path = db_path
        # 数据来源目录
        self.source_dirs = [
            r"..\材料\基础材料\课件pdf版\课件\无页眉版",
            r"..\课件"
        ]

        print("="*80)
        print("双向量数据库构建器")
        print("="*80)
        print(f"数据库路径: {db_path}")
        for i, source_dir in enumerate(self.source_dirs, 1):
            print(f"数据来源目录{i}: {source_dir}")
        print("="*80)

    def _extract_chapter(self, filename: str) -> int:
        """从文件名提取章节号
        
        支持多种格式：
        - Chapter+数字 (如 Chapter+1)
        - 第数字章 (如 第1章)
        - Ch+数字 (如 Ch1)
        - 直接的数字 (如 1, 2, 3)
        
        Args:
            filename: 文件名
            
        Returns:
            章节号（如果无法提取则返回0）
        """
        # 处理 Chapter+数字 格式
        chapter_match = re.search(r'Chapter\+(\d+)', filename)
        if chapter_match:
            return int(chapter_match.group(1))
        
        # 处理 第数字章 格式
        chapter_match = re.search(r'第(\d+)章', filename)
        if chapter_match:
            return int(chapter_match.group(1))
        
        # 处理 Ch+数字 格式
        chapter_match = re.search(r'Ch(\d+)', filename)
        if chapter_match:
            return int(chapter_match.group(1))
        
        # 处理文件名开头的数字
        chapter_match = re.search(r'^(\d+)[\s\-_\.]', filename)
        if chapter_match:
            return int(chapter_match.group(1))
        
        # 处理文件名中的独立数字（如 "1. 数据库概述"）
        chapter_match = re.search(r'(\d+)\.', filename)
        if chapter_match:
            chapter_num = int(chapter_match.group(1))
            # 只接受合理的章节号（1-20）
            if 1 <= chapter_num <= 20:
                return chapter_num
        
        # 根据文件名中的关键词推断章节
        chapter_keywords = {
            '数据库概述': 1,
            'MySQL环境搭建': 2,
            '关系数据模型': 3,
            'SELECT语句': 4,
            '运算符': 5,
            '排序与分页': 6,
            '多表查询': 7,
            '单行函数': 8,
            '聚合函数': 9,
            '子查询': 10,
            '创建和管理表': 11,
            '数据处理之增删改': 12,
            'MySQL数据类型精讲': 13,
            '约束': 14,
            '视图': 15,
            '存储过程与函数': 16,
            '变量、流程控制与游标': 17,
            '触发器': 18,
            'MySQL8其它新特性': 19
        }
        
        for keyword, chapter_num in chapter_keywords.items():
            if keyword in filename:
                return chapter_num
        
        return 0

    def _extract_keywords_from_content(self, content: str) -> List[str]:
        """从内容中提取关键词
        
        Args:
            content: 文本内容
            
        Returns:
            关键词列表
        """
        # 数据库领域关键词
        db_keywords = [
            '数据库', 'database', 'DBMS', 'SQL', '关系', 'relation',
            '表', 'table', '索引', 'index', '查询', 'query',
            '事务', 'transaction', 'ACID', '范式', 'normal form',
            '主键', 'primary key', '外键', 'foreign key',
            '视图', 'view', '触发器', 'trigger', '存储过程', 'stored procedure',
            '并发', 'concurrency', '锁', 'lock', '死锁', 'deadlock',
            '恢复', 'recovery', '备份', 'backup', '日志', 'log',
            '规范化', 'normalization', '函数依赖', 'functional dependency',
            'B树', 'B-tree', '哈希', 'hash', '聚簇', 'cluster',
            '完整性', 'integrity', '约束', 'constraint',
            '实体', 'entity', '属性', 'attribute', '联系', 'relationship',
            'E-R', 'ER', '模式', 'schema', '实例', 'instance',
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'JOIN', 'INNER', 'OUTER', 'LEFT', 'RIGHT', 'GROUP BY', 'ORDER BY',
            'WHERE', 'HAVING', 'DISTINCT', 'UNION', 'INTERSECT', 'EXCEPT'
        ]
        
        found_keywords = []
        content_lower = content.lower()
        
        for keyword in db_keywords:
            if keyword.lower() in content_lower:
                found_keywords.append(keyword)
        
        # 限制关键词数量，优先保留中文关键词
        chinese_keywords = [k for k in found_keywords if any('\u4e00' <= c <= '\u9fff' for c in k)]
        english_keywords = [k for k in found_keywords if not any('\u4e00' <= c <= '\u9fff' for c in k)]
        
        # 优先中文，然后是英文
        result = chinese_keywords[:5] + english_keywords[:3]
        return result[:8]  # 最多返回8个关键词

    def clean_existing_db(self):
        """清理现有数据库"""
        print("\n[步骤1] 清理现有数据库...")

        if os.path.exists(self.db_path):
            print(f"  找到现有数据库: {self.db_path}")
            backup_path = self.db_path + "_backup_" + str(int(os.path.getmtime(self.db_path)))

            try:
                shutil.copytree(self.db_path, backup_path)
                print(f"  已备份到: {backup_path}")
            except Exception as e:
                print(f"  备份失败: {e}")

            try:
                shutil.rmtree(self.db_path)
                print("  已删除现有数据库")
            except Exception as e:
                print(f"  删除失败: {e}")
        else:
            print("  无现有数据库")

    def initialize_dual_db(self):
        """初始化双向量数据库"""
        print("\n[步骤2] 初始化双向量数据库...")

        try:
            self.dual_db = DualVectorDBManager(
                db_path=self.db_path,
                use_memory_store=True
            )
            print("  主数据库初始化成功 (BAAI/bge-m3)")
            print("  备份数据库初始化成功 (BAAI/bge-large-zh)")
            return True
        except Exception as e:
            print(f"  初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def import_documents(self):
        """导入文档到双向量数据库"""
        print("\n[步骤3] 导入文档...")

        all_pdf_files = []
        
        # 收集所有目录中的PDF文件
        for source_dir in self.source_dirs:
            source_path = Path(source_dir)
            if not source_path.exists():
                print(f"  警告: 目录不存在: {source_path}")
                continue
            
            pdf_files = list(source_path.glob("*.pdf"))
            all_pdf_files.extend(pdf_files)
            print(f"  从 {source_dir} 找到 {len(pdf_files)} 个PDF文件")

        print(f"  总计找到 {len(all_pdf_files)} 个PDF文件")

        if len(all_pdf_files) == 0:
            print("  警告: 没有找到PDF文件")
            return False

        # 导入所有文档
        success_count = 0
        for pdf_file in all_pdf_files:
            try:
                print(f"    处理: {pdf_file.name}")

                # 使用DocumentProcessor处理PDF
                processor = DocumentProcessor(chunk_size=300, chunk_overlap=30)
                result = processor.process_pdf(str(pdf_file), course_name="数据库课程")
                chunks = result.get('chunks', [])

                if not chunks:
                    print(f"      警告: 未能提取内容")
                    continue

                # 提取章节号
                chapter = self._extract_chapter(pdf_file.name)
                
                # 添加到数据库（同时添加到主库和备份库）
                for i, chunk in enumerate(chunks):
                    if isinstance(chunk, dict):
                        content = chunk['content']
                        chunk_metadata = chunk.get('metadata', {})
                        page = chunk_metadata.get('page', i)
                        # 从内容中提取关键词
                        keywords = self._extract_keywords_from_content(content)
                    else:
                        content = chunk
                        page = i
                        keywords = []
                    
                    # 构建元数据
                    metadata = {
                        'source': pdf_file.name,  # 文件名
                        'chapter': chapter,  # 章节号
                        'page': page,  # 页码
                        'chunk_index': i,
                        'total_chunks': len(chunks),
                        'keywords': keywords,  # 关键词
                        'course': '数据库课程'
                    }

                    doc_id = f"{pdf_file.stem}_chunk_{i}"
                    self.dual_db.add_single_document(content, metadata, doc_id)

                success_count += 1
                print(f"      成功: {len(chunks)} 个文本块, 章节: {chapter}, 关键词示例: {keywords[:3] if 'keywords' in dir() else []}")

            except Exception as e:
                print(f"      失败: {e}")
                continue

        print(f"\n    成功导入 {success_count}/{len(all_pdf_files)} 个文件")
        return True

    def verify_database(self):
        """验证数据库"""
        print("\n[步骤4] 验证数据库...")

        try:
            stats = self.dual_db.get_stats()

            print(f"  数据库路径: {stats['db_path']}")
            print(f"\n  主数据库 (BAAI/bge-m3):")
            print(f"    总文档数: {stats['main_database']['total_documents']}")
            print(f"    集合名称: {stats['main_database']['collection_name']}")
            print(f"    嵌入模型: {stats['main_database']['embedding_model']}")
            print(f"\n  备份数据库 (BAAI/bge-large-zh):")
            print(f"    总文档数: {stats['backup_database']['total_documents']}")
            print(f"    集合名称: {stats['backup_database']['collection_name']}")
            print(f"    嵌入模型: {stats['backup_database']['embedding_model']}")

            # 测试搜索
            print("\n  测试搜索功能...")

            # 测试基本查询
            results = self.dual_db.search("什么是数据库？", top_k=3)
            print(f"    查询: '什么是数据库？' - 结果数: {len(results)}")
            if results:
                print(f"    第一个结果:")
                print(f"      来源: {results[0].get('metadata', {}).get('source', '未知')}")
                print(f"      章节: {results[0].get('metadata', {}).get('chapter', '未知')}")
                print(f"      关键词: {results[0].get('metadata', {}).get('keywords', [])[:3]}")

            # 测试SQL相关查询
            results = self.dual_db.search("SELECT语句", top_k=3)
            print(f"    查询: 'SELECT语句' - 结果数: {len(results)}")

            return True

        except Exception as e:
            print(f"  验证失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def build(self):
        """构建双向量数据库"""
        try:
            # 清理现有数据库
            self.clean_existing_db()

            # 初始化双向量数据库
            if not self.initialize_dual_db():
                return False

            # 导入文档
            if not self.import_documents():
                print("  警告: 文档导入失败")
                return False

            # 验证数据库
            if not self.verify_database():
                return False

            print("\n" + "="*80)
            print("双向量数据库构建完成！")
            print("="*80)
            print("\n配置信息:")
            print("  主模型: BAAI/bge-m3")
            print("  备用模型: BAAI/bge-large-zh")
            print("  数据库路径: chroma_db")
            print("  元数据包含: source(文件名), chapter(章节), page(页码), keywords(关键词)")
            print("="*80)
            return True

        except Exception as e:
            print(f"\n构建失败: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    builder = DualDBBuilder(db_path="./chroma_db")
    success = builder.build()

    if success:
        print("\n[OK] 成功！")
        sys.exit(0)
    else:
        print("\n[FAULT] 失败！")
        sys.exit(1)


if __name__ == "__main__":
    main()
