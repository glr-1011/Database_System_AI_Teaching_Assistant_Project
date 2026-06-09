import os
import json
from typing import List, Dict
from core.material.exercise_parser import ExerciseParser
from core.database.vector_store import VectorStore
from core.database.structured_db import StructuredDBManager
from config.config import settings


class ExerciseImporter:
    """练习题导入器
    
    负责将练习题导入到向量数据库和MySQL数据库
    """
    
    def __init__(self):
        """初始化导入器"""
        self.parser = ExerciseParser()
        self.vector_db = VectorStore(
            db_path=settings.VECTOR_DB_PATH,
            collection_name=settings.VECTOR_COLLECTION_NAME,
            embedding_model=settings.EMBEDDING_MODEL,
            use_default_embedding=False
        )
        self.structured_db = StructuredDBManager()
    
    def import_exercise_pdf(self, pdf_path: str) -> Dict:
        """导入单个练习题PDF文件
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            导入结果
        """
        try:
            # 解析PDF文件
            parse_result = self.parser.process_pdf(pdf_path)
            
            if parse_result['status'] != 'success':
                return {
                    'status': 'error',
                    'error': parse_result.get('error', '解析失败')
                }
            
            # 生成文本块
            chunks = self.parser.generate_chunks(
                parse_result['exercises'],
                parse_result['metadata']
            )
            
            # 导入到向量数据库
            # 提取文档内容和元数据
            documents = [chunk['content'] for chunk in chunks]
            metadatas = [chunk['metadata'] for chunk in chunks]
            
            # 添加到向量数据库
            success = self.vector_db.add_documents(documents, metadatas)
            doc_id = f"exercise_{parse_result['filename']}"
            
            # 导入到结构化数据库
            exercises_imported = 0
            for exercise in parse_result['exercises']:
                try:
                    self.structured_db.add_exercise(
                        chapter=parse_result['chapter'],
                        exercise_type=exercise['type'],
                        question_text=exercise['question'],
                        answer=exercise.get('answer'),
                        solution_sql=exercise.get('answer'),
                        difficulty=exercise['difficulty'],
                        source_file=parse_result['filename']
                    )
                    exercises_imported += 1
                except Exception as e:
                    print(f"导入练习题失败: {str(e)}")
                    continue
            
            return {
                'status': 'success',
                'filename': parse_result['filename'],
                'exercises_imported': exercises_imported,
                'chunks_imported': len(chunks),
                'doc_id': doc_id
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def import_exercise_directory(self, directory: str) -> Dict:
        """导入目录中的所有练习题PDF文件
        
        Args:
            directory: 目录路径
            
        Returns:
            导入结果汇总
        """
        try:
            # 获取目录中的所有PDF文件
            pdf_files = []
            for root, _, files in os.walk(directory):
                for file in files:
                    if file.lower().endswith('.pdf'):
                        pdf_files.append(os.path.join(root, file))
            
            if not pdf_files:
                return {
                    'status': 'error',
                    'error': '目录中没有PDF文件'
                }
            
            # 导入每个PDF文件
            results = []
            total_exercises = 0
            total_chunks = 0
            success_count = 0
            failed_count = 0
            
            for pdf_file in pdf_files:
                print(f"处理文件: {os.path.basename(pdf_file)}")
                result = self.import_exercise_pdf(pdf_file)
                results.append(result)
                
                if result['status'] == 'success':
                    success_count += 1
                    total_exercises += result.get('exercises_imported', 0)
                    total_chunks += result.get('chunks_imported', 0)
                else:
                    failed_count += 1
                    print(f"导入失败: {result.get('error', '未知错误')}")
            
            return {
                'status': 'success',
                'total_files': len(pdf_files),
                'success_count': success_count,
                'failed_count': failed_count,
                'total_exercises': total_exercises,
                'total_chunks': total_chunks,
                'results': results
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def import_sql_examples(self, directory: str) -> Dict:
        """导入SQL示例代码
        
        Args:
            directory: SQL文件目录
            
        Returns:
            导入结果
        """
        try:
            # 获取目录中的所有SQL文件
            sql_files = []
            for root, _, files in os.walk(directory):
                for file in files:
                    if file.lower().endswith('.sql'):
                        sql_files.append(os.path.join(root, file))
            
            if not sql_files:
                return {
                    'status': 'error',
                    'error': '目录中没有SQL文件'
                }
            
            # 导入每个SQL文件
            total_imported = 0
            for sql_file in sql_files:
                try:
                    with open(sql_file, 'r', encoding='utf-8') as f:
                        sql_content = f.read()
                    
                    # 提取SQL语句
                    sql_statements = self._extract_sql_statements(sql_content)
                    
                    for sql in sql_statements:
                        self.structured_db.add_sql_example(
                            chapter="SQL示例",
                            category="example",
                            sql_text=sql,
                            description=f"来自文件: {os.path.basename(sql_file)}",
                            source_file=os.path.basename(sql_file)
                        )
                        total_imported += 1
                    
                except Exception as e:
                    print(f"导入SQL文件 {sql_file} 失败: {str(e)}")
                    continue
            
            return {
                'status': 'success',
                'total_files': len(sql_files),
                'total_imported': total_imported
            }
            
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def _extract_sql_statements(self, sql_content: str) -> List[str]:
        """提取SQL语句
        
        Args:
            sql_content: SQL文件内容
            
        Returns:
            SQL语句列表
        """
        # 按分号分割SQL语句
        statements = []
        current_statement = []
        
        for line in sql_content.split('\n'):
            line = line.strip()
            if not line or line.startswith('--'):
                continue
            
            current_statement.append(line)
            if line.endswith(';'):
                statement = ' '.join(current_statement)
                statements.append(statement)
                current_statement = []
        
        # 处理最后一个未完成的语句
        if current_statement:
            statement = ' '.join(current_statement)
            if not statement.endswith(';'):
                statement += ';'
            statements.append(statement)
        
        return statements


if __name__ == "__main__":
    # 测试代码
    importer = ExerciseImporter()
    
    # 导入练习题
    exercise_dir = "C:\\Users\\churi\\OneDrive\\Desktop\\北京交通大学\\大创\\PyCharmMiscProject\\练习"
    result = importer.import_exercise_directory(exercise_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # 导入SQL示例
    sql_dir = "C:\\Users\\churi\\OneDrive\\Desktop\\北京交通大学\\大创\\PyCharmMiscProject\\代码"
    result = importer.import_sql_examples(sql_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
