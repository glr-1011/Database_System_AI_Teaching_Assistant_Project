import os
import sys
import time
import re
import io

# 设置标准输出为UTF-8编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.database.dual_vector_db_manager import DualVectorDBManager


def extract_metadata_from_doc_id(doc_id: str) -> dict:
    """从文档ID中提取元数据信息（增强版，支持多种文件名格式）
    
    支持的文件名格式：
    1. 第XX章_章节名_chunk_X
    2. ChapterXX_章节名_chunk_X
    3. 第XX讲_章节名_chunk_X
    4. 文档名_第XX章_chunk_X
    5. 文件名_chunk_X
    6. 文档名_章节名_chunk_X
    7. 数字序号_章节名_chunk_X
    8. 纯文件名_chunk_X
    """
    metadata = {}
    doc_id_lower = doc_id.lower()
    
    # ========== 提取章节号 (chapter) ==========
    # 模式1: "第XX章" 或 "第XX讲" 格式
    chapter_patterns = [
        r'第(\d+)章',    # 第1章, 第12章
        r'第(\d+)讲',    # 第1讲, 第8讲
        r'chapter[ _]?(\d+)',  # chapter1, chapter_1, Chapter 1
        r'ch[ _]?(\d+)',       # ch1, ch_1, CH 1
        r'^(\d+)[_-]',         # 1_章节名, 01-章节名
        r'(\d+)章',             # 1章, 12章 (无前缀)
    ]
    
    for pattern in chapter_patterns:
        match = re.search(pattern, doc_id, re.IGNORECASE)
        if match:
            try:
                metadata['chapter'] = int(match.group(1))
                break
            except ValueError:
                continue
    
    # ========== 提取章节名称 (chapter_name) ==========
    # 模式1: 第XX章_章节名_chunk
    chapter_name_patterns = [
        r'第\d+章[_-](.+?)[_-]chunk',      # 第1章_简介_chunk
        r'第\d+讲[_-](.+?)[_-]chunk',      # 第1讲_概述_chunk
        r'chapter[\s_]?\d+[_-](.+?)[_-]chunk',  # chapter1_简介_chunk
        r'ch[\s_]?\d+[_-](.+?)[_-]chunk',       # ch1_简介_chunk
        r'^\d+[_-](.+?)[_-]chunk',        # 1_简介_chunk
        r'([^_]+?)[_-]chunk_\d+',         # 章节名_chunk_0
        r'([^_]+?)[_-]chunk$',            # 章节名_chunk
    ]
    
    for pattern in chapter_name_patterns:
        match = re.search(pattern, doc_id)
        if match:
            chapter_name = match.group(1).strip()
            # 清理章节名称中的特殊字符
            chapter_name = re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z_-]', '', chapter_name)
            if chapter_name:
                metadata['chapter_name'] = chapter_name
                break
    
    # 如果没有找到章节名称，尝试从完整doc_id中提取（去除chunk部分）
    if 'chapter_name' not in metadata:
        # 移除chunk部分
        name_part = re.sub(r'[_-]?chunk[_-]?\d*$', '', doc_id)
        # 移除章节号前缀
        name_part = re.sub(r'^第\d+[章节讲][_-]?', '', name_part)
        name_part = re.sub(r'^chapter[\s_]?\d+[_-]?', '', name_part, flags=re.IGNORECASE)
        name_part = re.sub(r'^ch[\s_]?\d+[_-]?', '', name_part, flags=re.IGNORECASE)
        name_part = re.sub(r'^\d+[_-]', '', name_part)
        name_part = name_part.strip('_ -')
        if name_part:
            metadata['chapter_name'] = name_part
    
    # ========== 提取来源 (source) ==========
    # 尝试多种方式提取来源
    source_patterns = [
        # 模式1: 从完整路径提取（如果包含路径分隔符）
        r'([^\\/]+?)(?:_[^\\/]+)?_chunk',  # /path/to/文件名_chunk 或 /path/to/文件名_章节_chunk
        # 模式2: 从下划线分割中提取
        r'^([^_]+)',  # 文件名_chunk_0
        # 模式3: 直接使用doc_id去除chunk部分
        r'^(.+?)(?:_[^_]+)?_chunk',  # 文件名_章节_chunk
    ]
    
    source_extensions = ['.pdf', '.md', '.txt', '.docx']
    
    for pattern in source_patterns:
        match = re.search(pattern, doc_id)
        if match:
            source = match.group(1).strip()
            # 清理来源名称
            source = re.sub(r'[^\u4e00-\u9fff0-9a-zA-Z._-]', '', source)
            # 添加文件扩展名（如果没有）
            if source and not any(source.lower().endswith(ext) for ext in source_extensions):
                source = f"{source}.pdf"
            if source:
                metadata['source'] = source
                break
    
    # 如果还是没找到来源，使用章节名称作为来源
    if 'source' not in metadata and 'chapter_name' in metadata:
        metadata['source'] = f"{metadata['chapter_name']}.pdf"
    
    # 如果仍然没有来源，使用原始doc_id的前半部分
    if 'source' not in metadata:
        source_part = re.sub(r'[_-]?chunk.*$', '', doc_id)
        if source_part:
            metadata['source'] = f"{source_part}.pdf"
    
    # ========== 提取chunk索引 ==========
    chunk_pattern = re.search(r'chunk[_-]?(\d+)', doc_id)
    if chunk_pattern:
        try:
            metadata['chunk_index'] = int(chunk_pattern.group(1))
        except ValueError:
            pass
    
    return metadata


def extract_metadata_from_filename(filename: str) -> dict:
    """从文件名中提取元数据（增强版，专门处理文件名）"""
    metadata = {}
    filename_lower = filename.lower()
    
    # 去除文件扩展名
    name_without_ext = re.sub(r'\.(pdf|md|txt|docx?)$', '', filename, flags=re.IGNORECASE)
    
    # 提取章节号
    chapter_patterns = [
        r'第(\d+)章',
        r'第(\d+)讲',
        r'chapter[ _]?(\d+)',
        r'ch[ _]?(\d+)',
        r'^(\d+)[_-]',
        r'(\d+)章',
    ]
    
    for pattern in chapter_patterns:
        match = re.search(pattern, name_without_ext, re.IGNORECASE)
        if match:
            try:
                metadata['chapter'] = int(match.group(1))
                break
            except ValueError:
                continue
    
    # 提取章节名称（使用文件名作为章节名称）
    clean_name = name_without_ext
    clean_name = re.sub(r'^第\d+[章节讲][_-]?', '', clean_name)
    clean_name = re.sub(r'^chapter[\s_]?\d+[_-]?', '', clean_name, flags=re.IGNORECASE)
    clean_name = re.sub(r'^\d+[_-]', '', clean_name)
    clean_name = clean_name.strip('_ -')
    
    if clean_name:
        metadata['chapter_name'] = clean_name
        metadata['source'] = filename  # 使用原始文件名作为来源
    
    return metadata


def infer_knowledge_point(content: str, keywords: list) -> str:
    """从内容和关键词推断知识点（优化版：加强基础概念与其他知识点的区分）
    
    优化点：
    1. 使用加权评分替代顺序匹配
    2. 更具体的术语权重更高（如ACID、JOIN、范式等）
    3. "基础概念"权重显著降低，仅包含最通用的术语
    4. "基础概念"作为绝对最后备选，只有当所有其他知识点分数为0时才使用
    5. 支持多术语匹配累积评分
    6. 增加数据库设计相关术语的权重和数量
    """
    # 知识点映射：每个知识点包含术语及其权重
    # 策略：具体术语权重高，通用术语权重低
    knowledge_points_mapping = {
        '基础概念': [
            # 只保留最通用的术语，且权重极低
            ('概念', 0.3), ('定义', 0.3), ('介绍', 0.3), ('概述', 0.3),
            ('简介', 0.3), ('说明', 0.3), ('基本', 0.2), ('基础', 0.2)
        ],
        '数据模型': [
            ('关系', 2.5), ('relation', 2.5), ('表', 2.5), ('table', 2.5),
            ('实体', 2.5), ('entity', 2.5), ('属性', 2.5), ('attribute', 2.5),
            ('联系', 2.5), ('relationship', 2.5), ('e-r', 3.5), ('er', 3.5),
            ('模式', 2.5), ('schema', 2.5), ('数据模型', 3.5), ('实例', 2.5), ('instance', 2.5)
        ],
        'SQL语言': [
            ('select', 3.5), ('insert', 3.5), ('update', 3.5), ('delete', 3.5),
            ('create', 3.5), ('drop', 3.5), ('alter', 3.5), ('join', 3.5),
            ('inner', 3.0), ('outer', 3.0), ('left', 3.0), ('right', 3.0),
            ('group by', 3.5), ('order by', 3.5), ('where', 2.5), ('having', 3.5),
            ('distinct', 2.5), ('union', 3.0), ('intersect', 3.0), ('except', 3.0),
            ('from', 1.5), ('as', 1.5), ('on', 1.5), ('and', 0.5), ('or', 0.5), ('not', 0.5),
            ('in', 2.5), ('like', 2.5), ('between', 2.5), ('query', 2.5), ('查询', 2.5),
            ('子查询', 3.0), ('subquery', 3.0), ('exists', 3.0), ('case', 2.5)
        ],
        '事务管理': [
            ('事务', 3.5), ('transaction', 3.5), ('acid', 4.5), ('原子性', 4.0),
            ('一致性', 4.0), ('隔离性', 4.0), ('持久性', 4.0), ('回滚', 3.5),
            ('rollback', 3.5), ('提交', 3.5), ('commit', 3.5), ('begin', 2.5)
        ],
        '完整性约束': [
            ('主键', 4.0), ('primary key', 4.0), ('外键', 4.0), ('foreign key', 4.0),
            ('约束', 3.0), ('constraint', 3.0), ('唯一键', 3.5), ('unique', 3.5),
            ('检查约束', 3.5), ('check', 3.0), ('完整性', 3.0), ('integrity', 3.0),
            ('默认值', 2.5), ('default', 2.5), ('非空', 2.5), ('not null', 2.5)
        ],
        '索引': [
            ('索引', 4.0), ('index', 4.0), ('b树', 4.5), ('b-tree', 4.5),
            ('b+树', 4.5), ('哈希', 3.5), ('hash', 3.5), ('聚簇', 3.5),
            ('cluster', 3.5), ('查询优化', 3.0), ('性能优化', 2.5), ('索引结构', 4.0),
            ('倒排索引', 4.0), ('inverted', 3.5), ('全文索引', 3.5)
        ],
        '视图': [
            ('视图', 4.0), ('view', 4.0), ('虚拟表', 3.5), ('物化视图', 4.0),
            ('视图定义', 3.5), ('create view', 3.5)
        ],
        '存储过程与触发器': [
            ('存储过程', 4.0), ('stored procedure', 4.0), ('触发器', 4.0),
            ('trigger', 4.0), ('函数', 3.0), ('function', 3.0), ('游标', 3.0),
            ('cursor', 3.0), ('procedure', 3.5), ('pl/sql', 3.5), ('t-sql', 3.5)
        ],
        '并发控制': [
            ('并发', 3.5), ('concurrency', 3.5), ('锁', 4.0), ('lock', 4.0),
            ('死锁', 4.5), ('deadlock', 4.5), ('隔离级别', 4.0), ('locking', 3.5),
            ('并发控制', 4.0), ('活锁', 3.5), ('两阶段锁', 4.0), ('2pl', 4.0)
        ],
        '恢复与备份': [
            ('恢复', 3.5), ('recovery', 3.5), ('备份', 3.5), ('backup', 3.5),
            ('日志', 3.0), ('log', 3.0), ('事务日志', 3.5), ('灾难恢复', 3.5),
            ('wal', 4.0), ('检查点', 3.5), ('checkpoint', 3.5), ('归档日志', 3.5)
        ],
        '数据库设计': [
            # 增加更多数据库设计相关术语和权重
            ('范式', 4.5), ('normal form', 4.5), ('规范化', 4.0), ('normalization', 4.0),
            ('1nf', 4.5), ('2nf', 4.5), ('3nf', 4.5), ('bcnf', 4.5),
            ('4nf', 4.0), ('5nf', 4.0), ('函数依赖', 4.0), ('functional dependency', 4.0),
            ('多值依赖', 3.5), ('multivalued dependency', 3.5), ('数据冗余', 3.0),
            ('设计', 2.0), ('数据库设计', 4.0), ('er图', 4.0), ('实体关系图', 4.0),
            ('概念设计', 3.5), ('逻辑设计', 3.5), ('物理设计', 3.5),
            ('关系模式', 3.5), ('分解', 3.0), ('无损分解', 3.5), ('保持依赖', 3.5),
            ('候选键', 4.0), ('candidate key', 4.0), ('主属性', 3.0), ('非主属性', 3.0)
        ],
        '查询优化': [
            ('查询优化', 4.0), ('query optimization', 4.0), ('执行计划', 3.5),
            ('optimizer', 3.5), ('优化', 2.5), ('性能调优', 3.5), ('索引优化', 3.5),
            ('代价模型', 3.0), ('cost model', 3.0), ('连接顺序', 3.0), ('join order', 3.0)
        ],
        '安全性': [
            ('权限', 3.5), ('privilege', 3.5), ('授权', 3.5), ('grant', 3.5),
            ('撤销', 3.5), ('revoke', 3.5), ('用户', 2.0), ('user', 2.0),
            ('角色', 3.0), ('role', 3.0), ('安全', 2.5), ('security', 2.5),
            ('认证', 3.0), ('authentication', 3.0), ('加密', 3.0), ('encryption', 3.0)
        ],
        '数据仓库': [
            ('数据仓库', 4.0), ('data warehouse', 4.0), ('olap', 4.5),
            ('多维分析', 3.5), ('数据集市', 3.5), ('data mart', 3.5),
            ('etl', 4.0), ('数据抽取', 3.5), ('数据转换', 3.5), ('数据加载', 3.5),
            ('星型模型', 4.0), ('雪花模型', 4.0), ('事实表', 3.5), ('维度表', 3.5)
        ]
    }
    
    content_lower = content.lower()
    
    # 计算每个知识点的匹配分数
    scores = {}
    
    for knowledge_point, term_weight_list in knowledge_points_mapping.items():
        score = 0.0
        for term, weight in term_weight_list:
            term_lower = term.lower()
            # 检查内容中是否包含该术语
            if term_lower in content_lower:
                score += weight
            # 检查关键词中是否包含该术语
            for kw in keywords:
                if isinstance(kw, str):
                    kw_lower = kw.lower()
                    if term_lower in kw_lower or kw_lower in term_lower:
                        score += weight * 0.5  # 关键词匹配权重减半
        
        scores[knowledge_point] = score
    
    # 找到分数最高的知识点
    max_score = max(scores.values())
    
    # 如果最高分大于0，返回对应的知识点
    if max_score > 0:
        # 按分数排序，选择最高的
        sorted_kp = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        # "基础概念"作为最后备选：只有当所有其他知识点分数为0时才使用
        top_kp, top_score = sorted_kp[0]
        
        if top_kp == '基础概念':
            # 检查是否有其他知识点有任何分数
            for kp, score in sorted_kp[1:]:
                if score > 0:
                    # 如果有其他知识点有分数，选择分数最高的那个
                    return kp
            # 如果没有其他知识点有分数，才返回基础概念
            return '基础概念'
        
        return top_kp
    
    return '未知'


def generate_content_summary(content: str, max_length: int = 100) -> str:
    """生成内容摘要（简化版，基于关键词和句子提取）"""
    if not content:
        return ""
    
    # 去除多余空白
    content = re.sub(r'\s+', ' ', content).strip()
    
    # 如果内容很短，直接返回
    if len(content) <= max_length:
        return content
    
    # 提取前几个字符并在句子边界处截断
    summary = content[:max_length]
    # 找到最后一个句子结束符
    last_period = max(summary.rfind('。'), summary.rfind('！'), summary.rfind('？'), summary.rfind('.'), summary.rfind('!'), summary.rfind('?'))
    if last_period > max_length // 2:
        summary = summary[:last_period + 1]
    
    return summary.strip()


def enhance_metadata():
    """增强文档元数据：补充source、chapter、chapter_name、knowledge_point和content_summary字段"""
    print("开始增强文档元数据...")
    
    # 初始化双向量数据库管理器
    db = DualVectorDBManager()
    
    # 处理主数据库
    print("\n=== 处理主数据库 ===")
    process_database(db.main_db, "主数据库")
    
    # 处理备份数据库
    print("\n=== 处理备份数据库 ===")
    process_database(db.backup_db, "备份数据库")


def process_database(vector_store, db_name: str):
    """处理单个数据库"""
    # 获取所有文档
    documents = vector_store.get_all_documents()
    print(f"找到 {len(documents)} 个文档")
    
    processed_count = 0
    updated_count = 0
    failed_count = 0
    
    # 统计各字段的填充情况
    stats = {
        'source': {'filled': 0, 'empty': 0},
        'chapter': {'filled': 0, 'empty': 0},
        'chapter_name': {'filled': 0, 'empty': 0},
        'knowledge_point': {'filled': 0, 'empty': 0},
        'content_summary': {'filled': 0, 'empty': 0},
    }
    
    for doc in documents:
        doc_id = doc['id']
        content = doc.get('content', '')
        metadata = doc.get('metadata', {})
        keywords = metadata.get('keywords', [])
        
        try:
            needs_update = False
            new_metadata = metadata.copy()
            
            # 1. 从文档ID提取source、chapter、chapter_name等信息
            extracted_metadata = extract_metadata_from_doc_id(doc_id)
            
            # 处理source字段
            if new_metadata.get('source') in ['', '未知', None]:
                if 'source' in extracted_metadata:
                    new_metadata['source'] = extracted_metadata['source']
                    needs_update = True
            
            # 处理chapter字段
            if new_metadata.get('chapter') in ['', '未知', None]:
                if 'chapter' in extracted_metadata:
                    new_metadata['chapter'] = extracted_metadata['chapter']
                    needs_update = True
            
            # 处理chapter_name字段
            if new_metadata.get('chapter_name') in ['', '未知', None]:
                if 'chapter_name' in extracted_metadata:
                    new_metadata['chapter_name'] = extracted_metadata['chapter_name']
                    needs_update = True
            
            # 2. 尝试从metadata中已有的filename字段提取（如果存在）
            if 'filename' in metadata and metadata['filename']:
                filename_meta = extract_metadata_from_filename(metadata['filename'])
                if new_metadata.get('source') in ['', '未知', None] and 'source' in filename_meta:
                    new_metadata['source'] = filename_meta['source']
                    needs_update = True
                if new_metadata.get('chapter') in ['', '未知', None] and 'chapter' in filename_meta:
                    new_metadata['chapter'] = filename_meta['chapter']
                    needs_update = True
                if new_metadata.get('chapter_name') in ['', '未知', None] and 'chapter_name' in filename_meta:
                    new_metadata['chapter_name'] = filename_meta['chapter_name']
                    needs_update = True
            
            # 3. 推断知识点（强制重新计算所有文档的知识点）
            knowledge_point = infer_knowledge_point(content, keywords)
            if knowledge_point != '未知' and knowledge_point != new_metadata.get('knowledge_point'):
                new_metadata['knowledge_point'] = knowledge_point
                needs_update = True
            
            # 4. 添加内容概括
            if 'content_summary' not in new_metadata or new_metadata['content_summary'] in ['', None]:
                summary = generate_content_summary(content)
                if summary:
                    new_metadata['content_summary'] = summary
                    needs_update = True
            
            # 5. 更新文档
            if needs_update:
                # 使用update_document方法更新元数据
                success = vector_store.update_document(doc_id, metadata=new_metadata)
                if success:
                    updated_count += 1
                else:
                    failed_count += 1
                    print(f"[失败] 无法更新文档 {doc_id}")
            
            processed_count += 1
            
            # 统计填充情况
            stats['source']['filled' if new_metadata.get('source') not in ['', '未知', None] else 'empty'] += 1
            stats['chapter']['filled' if new_metadata.get('chapter') not in ['', '未知', None] else 'empty'] += 1
            stats['chapter_name']['filled' if new_metadata.get('chapter_name') not in ['', '未知', None] else 'empty'] += 1
            stats['knowledge_point']['filled' if new_metadata.get('knowledge_point') not in ['', '未知', None] else 'empty'] += 1
            stats['content_summary']['filled' if new_metadata.get('content_summary') not in ['', None] else 'empty'] += 1
            
            # 进度显示
            if processed_count % 500 == 0:
                print(f"已处理: {processed_count}/{len(documents)}")
            
        except Exception as e:
            failed_count += 1
            print(f"[失败] 处理文档 {doc_id} 时出错: {str(e)}")
    
    print(f"\n{db_name}处理完成!")
    print(f"已处理: {processed_count} 个文档")
    print(f"成功更新: {updated_count} 个文档")
    print(f"失败: {failed_count} 个文档")
    
    # 输出字段填充统计
    print("\n字段填充统计:")
    for field, counts in stats.items():
        total = counts['filled'] + counts['empty']
        percentage = (counts['filled'] / total) * 100 if total > 0 else 0
        print(f"  {field}: {counts['filled']}/{total} ({percentage:.1f}%)")


if __name__ == "__main__":
    enhance_metadata()
