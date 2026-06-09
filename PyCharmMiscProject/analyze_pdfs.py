#!/usr/bin/env python3
"""
分析PDF文件内容，提取实体和实体间的关系
"""

import os
import sys
import PyPDF2
import re
import jieba.posseg as pseg
import hanlp
from typing import List, Dict, Set, Tuple, Any

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

class PDFAnalyzer:
    """PDF文件分析器"""
    
    def __init__(self):
        """初始化PDF分析器"""
        # 数据库领域关键词
        self.domain_keywords = {
            '数据库', '事务', '索引', '范式', '主键', '外键', '约束',
            'SQL', '查询', '插入', '更新', '删除', '创建', '修改',
            '表', '视图', '存储过程', '触发器', '函数', '游标',
            'ACID', '隔离级别', '锁', '并发', '一致性', '持久性',
            '原子性', 'B树', '哈希', '聚簇索引', '非聚簇索引',
            '关系模型', '实体', '属性', '关系', 'ER图', '规范化',
            '1NF', '2NF', '3NF', 'BCNF', '第四范式', '第五范式',
            'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER',
            'TRUNCATE', 'RENAME', 'COMMIT', 'ROLLBACK', 'SAVEPOINT',
            'GRANT', 'REVOKE', 'MERGE', 'UPSERT', 'REPLACE',
            'FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT', 'OFFSET',
            'JOIN', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'FULL JOIN',
            'CROSS JOIN', 'SELF JOIN', 'NATURAL JOIN',
            'ON', 'USING', 'AS', 'DISTINCT', 'TOP', 'ALL', 'ANY', 'SOME',
            'LIKE', 'IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL', 'EXISTS', 'NOT EXISTS',
            'UNION', 'UNION ALL', 'INTERSECT', 'EXCEPT', 'MINUS',
            'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'COALESCE', 'NULLIF',
            'COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'STRING_AGG',
            'STDDEV', 'VARIANCE', 'MEDIAN', 'MODE', 'PERCENTILE',
            'INT', 'INTEGER', 'VARCHAR', 'CHAR', 'TEXT', 'DATE', 'TIME', 
            'DATETIME', 'TIMESTAMP', 'BOOLEAN', 'BOOL', 'FLOAT', 'DOUBLE', 
            'DECIMAL', 'NUMERIC', 'BLOB', 'CLOB', 'JSON', 'XML',
            'BIGINT', 'SMALLINT', 'TINYINT', 'ENUM', 'SET',
            'GEOMETRY', 'POINT', 'LINESTRING', 'POLYGON',
            '连接', '内连接', '外连接', '左连接', '右连接', '子查询',
            '聚合', '分组', '排序', '分页', '事务日志', '备份', '恢复',
            '索引优化', '查询优化', '执行计划', '死锁', '活锁', '饥饿',
            '读写分离', '分库分表', '数据迁移', '数据同步',
            '嵌套查询', '相关子查询', '非相关子查询', '标量子查询',
            '表表达式', 'CTE', 'WITH子句', '递归查询', '层次查询',
            '窗口函数', '分析函数', 'ROW_NUMBER', 'RANK', 'DENSE_RANK',
            'LAG', 'LEAD', 'PARTITION BY', 'OVER',
            'MySQL', 'PostgreSQL', 'Oracle', 'SQL Server', 'SQLite', 'MongoDB',
            'Redis', 'Elasticsearch', 'Cassandra', 'HBase', 'MariaDB',
            'TiDB', 'OceanBase', 'PolarDB', 'GaussDB',
            'JDBC', 'ODBC', 'ORM', 'SQL注入', '参数化查询', '存储引擎',
            'InnoDB', 'MyISAM', 'Memory', '临时表', '视图', '同义词',
            '序列', '自增', 'UUID', '外键约束', '唯一约束', '非空约束',
            '默认值', '检查约束', '索引覆盖', '复合索引', '前缀索引',
            '全文索引', '空间索引', '位图索引', '倒排索引',
            '主从复制', '读写分离', '负载均衡', '高可用', '容灾',
            '分片', '分区', '水平分区', '垂直分区', '范围分区', '哈希分区',
            '列式存储', '行式存储', 'OLTP', 'OLAP', 'HTAP',
            '连接池', '缓存', '预编译', '批处理', '批量插入',
            '执行计划', 'EXPLAIN', '索引提示', '查询重写', '统计信息',
            '索引选择性', '基数', '过滤因子', '回表', '索引扫描', '全表扫描',
            '查询缓存', '结果缓存', '缓冲池', '脏页', '检查点',
            '权限管理', '角色', '用户', '授权', '撤销', '审计',
            '加密', '脱敏', '数据备份', '增量备份', '差异备份',
            '日志', '二进制日志', '重做日志', '撤销日志',
            'ER模型', '实体关系', '属性', '关系', '基数',
            '一对一', '一对多', '多对多', '继承', '泛化',
            '弱实体', '强实体', '依赖关系', '标识依赖',
            '字符串函数', '数字函数', '日期函数', '转换函数',
            'SUBSTRING', 'CONCAT', 'LENGTH', 'TRIM', 'UPPER', 'LOWER',
            'ABS', 'ROUND', 'FLOOR', 'CEILING', 'POWER', 'SQRT',
            'NOW', 'CURRENT_DATE', 'CURRENT_TIME', 'DATE_ADD', 'DATE_SUB',
            'CAST', 'CONVERT', 'TRY_CAST', 'TRY_CONVERT',
            '触发器', '存储过程', '函数', '游标', '事务',
            '保存点', '隔离级别', '读未提交', '读已提交', '可重复读', '串行化',
            '幻读', '脏读', '不可重复读', '乐观锁', '悲观锁',
            '行锁', '表锁', '页锁', '间隙锁', '临键锁',
            '监控', '告警', '性能分析', '慢查询', '死锁检测',
            '容量规划', '扩容', '缩容', '迁移', '升级',
            '补丁', '维护', '优化', '调优', '故障排查'
        }
        
        # 关系类型
        self.relation_types = {
            'has_property', 'includes', 'belongs_to', 'is_a', 'uses', 'implements',
            'depends_on', 'affects', 'optimizes', 'supports', 'replaces', 'extends'
        }
        
        # 初始化HanLP依存句法分析模型
        try:
            # 使用中文依存句法分析模型
            self.dependency_parser = hanlp.load(hanlp.pretrained.dep.CTB7_BIAFFINE_DEP_ZH)
        except Exception as e:
            print(f"加载HanLP模型失败: {e}")
            self.dependency_parser = None
    
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """从PDF文件中提取文本
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            提取的文本
        """
        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text = ""
                for page_num in range(len(reader.pages)):
                    page = reader.pages[page_num]
                    text += page.extract_text() + "\n"
                return text
        except Exception as e:
            print(f"提取PDF文本失败: {e}")
            return ""
    
    def extract_entities(self, text: str) -> Set[str]:
        """从文本中提取实体
        
        Args:
            text: 文本内容
            
        Returns:
            实体集合
        """
        entities = set()
        
        # 提取领域关键词作为实体
        for keyword in self.domain_keywords:
            if keyword in text:
                entities.add(keyword)
        
        # 提取长度大于2的连续中文词，过滤无意义的短语
        chinese_words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
        # 扩展无意义短语列表
        meaningless_phrases = {
            # 连接词和过渡词
            '从而', '就叫', '对应的', '若子', '掉重', '联接', '即建', '用是', '若条', 
            '须放', '后有', '提供', '已支', '后无', '适用', '是保', '中两', '段的', 
            '对某', '个为', '赋予', '则学', '询这', '的数', '后必', '记录', '用主', 
            '用于', '函数', '表示', '还应', '候选', '怎么', '相关', '回滚', '概念', 
            '索引', '并未', '只能', '正确', '比较', '硬故', '强磁', '可以', '表中', 
            '查找', '行出', '中包', '中纯', '子查', '复合', '的作', '右自', '在做', 
            '这样', '这个', '那个', '这些', '那些', '如果', '但是', '因为', '所以', 
            '然后', '并且', '或者', '虽然', '然而', '因此', '此外', '另外', '同时', 
            '例如', '比如', '假如', '假设', '即使', '尽管', '不管', '无论', '只要', 
            '只有', '除非', '除了', '关于', '对于', '至于', '按照', '根据', '通过', 
            '利用', '使用', '采用', '应用', '实现', '完成', '达到', '提高', '增加', 
            '减少', '降低', '改善', '改进', '优化', '增强', '加强', '减弱', '削弱', 
            '影响', '作用', '效果', '结果', '后果', '非常', '特别', '尤其', '更加', 
            '最多', '最少', '最大', '最小', '首先', '其次', '最后', '第一', '第二', 
            '第三', '总之', '综上所述', '因此', '所以', '然而', '但是', '可是', '不过', 
            '另外', '此外', '同时', '并且', '而且', '或者', '要么', '与其', '不如', 
            '不仅', '而且', '既', '又', '如果', '假如', '要是', '即使', '尽管', 
            '不管', '无论', '只要', '只有', '除非', '除了', '关于', '对于', '至于', 
            '按照', '根据', '通过', '利用', '使用', '采用', '应用', '实现', '完成', 
            '达到', '提高', '增加', '减少', '降低', '改善', '改进', '优化', '增强', 
            '加强', '减弱', '削弱', '影响', '作用', '效果', '结果', '后果', '原因', 
            '结果', '目的', '手段', '方法', '途径', '方式', '形式', '内容', '结构', 
            '功能', '作用', '意义', '价值', '重要性', '必要性', '可能性', '必然性', 
            '偶然性', '普遍性', '特殊性', '共性', '个性', '本质', '现象', '内容', 
            '形式', '原因', '结果', '目的', '手段', '方法', '途径', '方式', '形式', 
            '内容', '结构', '功能', '作用', '意义', '价值', '重要性', '必要性', 
            '可能性', '必然性', '偶然性', '普遍性', '特殊性', '共性', '个性', '本质', 
            '现象', '优点', '缺点', '优势', '劣势', '长处', '短处', '好处', '坏处', 
            '利', '弊', '得', '失', '成功', '失败', '胜利', '失败', '进步', '退步', 
            '发展', '停滞', '增长', '减少', '上升', '下降', '提高', '降低', '增强', 
            '减弱', '扩大', '缩小', '增加', '减少', '提高', '降低', '增强', '减弱', 
            '扩大', '缩小', '上升', '下降', '增长', '减少', '发展', '停滞', '成功', 
            '失败', '胜利', '失败', '进步', '退步', '优点', '缺点', '优势', '劣势', 
            '长处', '短处', '好处', '坏处', '利', '弊', '得', '失', '正确', '错误', 
            '对', '错', '是', '非', '好', '坏', '优', '劣', '善', '恶', '美', '丑', 
            '真', '假', '实', '虚', '有', '无', '存在', '不存在', '出现', '消失', 
            '产生', '灭亡', '开始', '结束', '起点', '终点', '过程', '结果', '原因', 
            '结果', '前提', '结论', '条件', '结果', '原因', '结果', '目的', '手段', 
            '方法', '途径', '方式', '形式', '内容', '结构', '功能', '作用', '意义', 
            '价值', '重要性', '必要性', '可能性', '必然性', '偶然性', '普遍性', 
            '特殊性', '共性', '个性', '本质', '现象', '内容', '形式', '原因', '结果', 
            '目的', '手段', '方法', '途径', '方式', '形式', '内容', '结构', '功能', 
            '作用', '意义', '价值', '重要性', '必要性', '可能性', '必然性', '偶然性', 
            '普遍性', '特殊性', '共性', '个性', '本质', '现象',
            # 新增无意义短语
            '就是', '不是', '但是', '可是', '然而', '所以', '因此', '因为', '由于',
            '如果', '假如', '要是', '即使', '尽管', '不管', '无论', '只要', '只有',
            '除非', '除了', '关于', '对于', '至于', '按照', '根据', '通过', '利用',
            '使用', '采用', '应用', '实现', '完成', '达到', '提高', '增加', '减少',
            '降低', '改善', '改进', '优化', '增强', '加强', '减弱', '削弱', '影响',
            '作用', '效果', '结果', '后果', '非常', '特别', '尤其', '更加', '最多',
            '最少', '最大', '最小', '首先', '其次', '最后', '第一', '第二', '第三',
            '总之', '综上所述', '另外', '此外', '同时', '并且', '而且', '或者', '要么',
            '与其', '不如', '不仅', '而且', '既', '又', '这样', '那样', '这些', '那些'
        }
        
        # 领域相关词汇列表
        domain_related_words = {
            '数据库', '事务', '索引', '范式', 'SQL', '查询', '表', '视图', '存储', 
            '过程', '触发器', '函数', '约束', '完整性', '并发', '控制', '恢复', 
            '安全', '设计', '模型', '关系', '属性', '实体', '键', '外键', '主键', 
            '候选', '码', '依赖', '规范化', '优化', '执行', '计划', '锁', '隔离', 
            '级别', '备份', '日志', '故障', '权限', '授权', '审计', '加密', '访问', 
            '控制', '连接', '子查询', '聚合', '分组', '排序', '分页', '事务日志', 
            '索引优化', '查询优化', '执行计划', '死锁', '活锁', '饥饿', '读写分离', 
            '分库分表', '数据迁移', '数据同步', '嵌套查询', '相关子查询', '非相关子查询', 
            '标量子查询', '表表达式', 'CTE', 'WITH子句', '递归查询', '层次查询', 
            '窗口函数', '分析函数', '主从复制', '负载均衡', '高可用', '容灾', '分片', 
            '分区', '水平分区', '垂直分区', '范围分区', '哈希分区', '列式存储', 
            '行式存储', 'OLTP', 'OLAP', 'HTAP', '连接池', '缓存', '预编译', '批处理', 
            '批量插入', 'EXPLAIN', '索引提示', '查询重写', '统计信息', '索引选择性', 
            '基数', '过滤因子', '回表', '索引扫描', '全表扫描', '查询缓存', '结果缓存', 
            '缓冲池', '脏页', '检查点', '权限管理', '角色', '用户', '撤销', '脱敏', 
            '数据备份', '增量备份', '差异备份', '二进制日志', '重做日志', '撤销日志', 
            'ER模型', '实体关系', '基数', '一对一', '一对多', '多对多', '继承', '泛化', 
            '弱实体', '强实体', '依赖关系', '标识依赖', '字符串函数', '数字函数', 
            '日期函数', '转换函数', '隔离级别', '读未提交', '读已提交', '可重复读', 
            '串行化', '幻读', '脏读', '不可重复读', '乐观锁', '悲观锁', '行锁', '表锁', 
            '页锁', '间隙锁', '临键锁', '监控', '告警', '性能分析', '慢查询', '死锁检测', 
            '容量规划', '扩容', '缩容', '迁移', '升级', '补丁', '维护', '调优', '故障排查'
        }
        
        # 使用词性分析过滤无意义实体
        # 有意义的词性列表
        meaningful_pos = {'n', 'nr', 'ns', 'nt', 'nw', 'nz', 'v', 'vd', 'vn', 'a', 'ad', 'an', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'}
        # 无意义的词性列表
        meaningless_pos = {'u', 'xc', 'xu', 'xx', 'p', 'c', 'd', 'm', 'q', 'r', 't', 'y', 'z'}
        
        # 对中文文本进行词性标注
        words_with_pos = pseg.cut(text)
        for word, pos in words_with_pos:
            # 只保留有意义的词性
            if pos not in meaningless_pos:
                # 过滤无意义的短语
                if not any(phrase in word for phrase in meaningless_phrases):
                    # 检查是否是有意义的领域相关词汇
                    if any(domain_word in word for domain_word in domain_related_words) or word in self.domain_keywords:
                        if len(word) >= 2:
                            entities.add(word)
        
        # 提取英文术语
        english_terms = re.findall(r'[A-Za-z]+(?:\s+[A-Za-z]+)*', text)
        for term in english_terms:
            term = term.strip()
            if len(term) > 1:
                # 提取全大写的术语或领域关键词
                if term.isupper() or term in self.domain_keywords:
                    # 过滤无意义的英文单词
                    if term not in ['IS', 'NO', 'OK', 'TO', 'BY', 'AS', 'ON', 'IN', 'OR', 'AND', 'NOT', 'FOR', 'FROM', 'WITH', 'THEN', 'ELSE', 'END', 'BEGIN', 'IF', 'WHILE', 'DO', 'TRY', 'CATCH', 'CASE', 'RETURN', 'BREAK', 'CONTINUE', 'GOTO', 'EXIT', 'DECLARE', 'SET', 'GET', 'PUT', 'POST', 'DELETE', 'UPDATE', 'INSERT', 'SELECT']:
                        entities.add(term)
        
        # 过滤掉明显不是实体的短语
        filtered_entities = set()
        # 扩展无意义实体列表
        meaningless_entities = {
            '从而造', '就叫做', '对应的是', '若子查询', '掉重复', '联接就', '即建立', '用是用来', 
            '若条件', '须放在', '后有无', '提供驱动', '已支持', '适用范围', '是保留', '中两种', 
            '段的排', '对某个', '个字为', '赋予权', '则学生', '询这样', '的数据', '后必须', 
            '记录的', '用主键', '用于阅', '函数将', '层次模', '函数提', '表示方', '还应该', 
            '中不加', '复合候', '的作用', '右自然', '这个逗号和', '示通配符', '一个实体中不能只有', 
            '我会复查考卷', '不会影', '行或列', '什么作用', '发生的动作描述为联系', '系统断电等', 
            '它描述数据在系统内部的', '附近有语法错误', '使存储在', '到日志文件中', '支持第一个', 
            '发生时', '不可重复读', '则输出', '很少对基表进行增删操作', '先写日志文件', '中不加单引号', 
            '则执行该触发器的动', '如果先写日志', '女软件', '中某些元组有', '也转义', '后不能加', 
            '一个语义', '录号次序', '增广律', '当在一个视图上定义一个触发器', '触发器的执行过程', 
            '北京交通大学软件学院', 'AFTER', 'SG', 'SABC', '在关系模式', '使事务在执行过程中以非控制方式终止', 
            '则父查询的', '升序或降序重新组', '左上角写', 'INGRES', '缺省值', '结果中元组的个数', 
            '一定是', '不是一个实体', '中这些元组在操作时被舍弃了', '找差异', 'EXEC', '保留右边关系', 
            '自动完成', '瘦客户端', '邮件主题', '触发器的动作不会被执行', '的课程', 'SNO', 
            '它是按计算机系统的观点来', '的每个事件', '恢复机制', '是必须的', 'FIPS', '关系操作结果的关系模式', 
            '否则显示', '四元联系', '只对这', '体系结构', '特别说明', '作为实体名称', '中行数之积', 
            '但没有修改数据库', 'SN', 'VI', '的用法', '在执行触发器动作', 'DBTG', 'ADD', '两个关系', 
            '完整性', '如果先写了数据库修改', 'NTS', '即便如此', '中的部分属性', 'INDEX', '检索速度', 
            'CD', '无需预编译', '而不执行该事件本身', '才会被触发', 'NULL', 'CR', '即元数', 
            '物理模型是对数据最底层的抽', '出列名无实际意义', 'FENG', 'CN', '中例子', '仅有二列数据', 
            '或多列上', '排序才有效', 'GTO', '磁头碰撞', 'ISO', '来问我', '答题人学号为', '互斥锁', 
            '只产生逻辑真值', '多值属性', 'PUBLIC', '只有第', '哪几个是', '分解律', 'TOP', '排序', 
            '此语句', 'FLOAT', 'XY', '填空值', 'PSM', 'SQLWARNING', '排序操作后只有打开了排序成功后的新表文件', 
            '这时内存中的信息丢', '如果把悬浮元组也保存在结果关系中', '应是一句完整的话', '中的悬浮元组', 
            '的硬件错误', '三元联系', 'DLL', 'SNUM', 'CNUM', '答题人学号', '宿主操作系统以及网络平台', 
            'WHEN', '若不写', 'DEF', 'USING', '子查询', '行级触发器', '丢卷子者成绩计为', 'DM', 
            'ASIF', 'DECIMAL', '如特定类型', 'CORRESPONDING', '共享锁', 'VAR', '指定的学号', '幻读', 
            '可串行化', 'OPEN', '标识符', '男软件', 'CNO', '当用户将建', '丢失更新', '自然连接', 
            'STOP', '刘光辉', '先后顺序重排的操作', '共同组成', '若需要', 'NO', '的课程的详细情况', 
            '信息表', '个性化', '这样的', '那样的', '这些的', '那些的', '如果的', '但是的', 
            '因为的', '所以的', '然后的', '并且的', '或者的', '虽然的', '然而的', '因此的', 
            '此外的', '另外的', '同时的', '例如的', '比如的', '假如的', '假设的', '即使的', 
            '尽管的', '不管的', '无论的', '只要的', '只有的', '除非的', '除了的', '关于的', 
            '对于的', '至于的', '按照的', '根据的', '通过的', '利用的', '使用的', '采用的', 
            '应用的', '实现的', '完成的', '达到的', '提高的', '增加的', '减少的', '降低的', 
            '改善的', '改进的', '优化的', '增强的', '加强的', '减弱的', '削弱的', '影响的', 
            '作用的', '效果的', '结果的', '后果的',
            # 新增无意义实体
            '这个是', '那个是', '这些是', '那些是', '如果是', '但是是', '因为是', '所以是',
            '然后是', '并且是', '或者是', '虽然是', '然而是', '因此是', '此外是', '另外是',
            '同时是', '例如是', '比如是', '假如是', '假设是', '即使是', '尽管是', '不管是',
            '无论是', '只要是', '只有是', '除非是', '除了是', '关于是', '对于是', '至于是',
            '按照是', '根据是', '通过是', '利用是', '使用是', '采用是', '应用是', '实现是',
            '完成是', '达到是', '提高是', '增加是', '减少是', '降低是', '改善是', '改进是',
            '优化是', '增强是', '加强是', '减弱是', '削弱是', '影响是', '作用是', '效果是',
            '结果是', '后果是', '非常是', '特别是', '尤其是', '更加是', '最多是', '最少是',
            '最大是', '最小是', '首先是', '其次是', '最后是', '第一是', '第二是', '第三是',
            '总之是', '综上所述是', '另外是', '此外是', '同时是', '并且是', '而且是', '或者是',
            '要么是', '与其是', '不如是', '不仅是', '而且是', '既是', '又是', '这样是',
            '那样是', '这些是', '那些是'
        }
        
        for entity in entities:
            # 过滤掉太短的实体
            if len(entity) < 2:
                continue
            # 过滤掉包含特殊字符的实体
            if any(char in entity for char in ['\n', ' ', '\t', '\r', '\\', '/', ',', '.', ';', ':', '!', '?', '"', "'", '(', ')', '[', ']', '{', '}', '<', '>', '=', '+', '-', '*', '/', '%', '^', '&', '|', '~', '`']):
                continue
            # 过滤掉无意义的短语
            if entity in meaningless_entities:
                continue
            # 过滤掉纯数字或包含数字的实体
            if re.fullmatch(r'\d+', entity):
                continue
            # 过滤掉由单个字符重复组成的实体
            if len(set(entity)) == 1:
                continue
            # 过滤掉常见的无意义实体
            if len(entity) <= 2 and entity not in self.domain_keywords:
                continue
            # 过滤掉包含无意义短语的实体
            if any(phrase in entity for phrase in meaningless_phrases):
                continue
            filtered_entities.add(entity)
        
        return filtered_entities
    
    def extract_relations(self, text: str, entities: Set[str]) -> List[Tuple[str, str, str]]:
        """提取实体间的关系
        
        Args:
            text: 文本内容
            entities: 实体集合
            
        Returns:
            关系列表，格式为 (实体1, 关系类型, 实体2)
        """
        relations = []
        entity_list = list(entities)
        
        # 改进的关系提取规则，使用更高级的模式匹配
        relation_patterns = [
            # 基本关系模式
            (r'(\w+)\s+是\s+(\w+)', 'is_a'),
            (r'(\w+)\s+包括\s+(\w+)', 'includes'),
            (r'(\w+)\s+包含\s+(\w+)', 'includes'),
            (r'(\w+)\s+属于\s+(\w+)', 'belongs_to'),
            (r'(\w+)\s+有\s+(\w+)', 'has_property'),
            (r'(\w+)\s+使用\s+(\w+)', 'uses'),
            (r'(\w+)\s+实现\s+(\w+)', 'implements'),
            (r'(\w+)\s+依赖\s+(\w+)', 'depends_on'),
            (r'(\w+)\s+影响\s+(\w+)', 'affects'),
            (r'(\w+)\s+优化\s+(\w+)', 'optimizes'),
            (r'(\w+)\s+支持\s+(\w+)', 'supports'),
            
            # 增强的关系模式
            (r'(\w+)\s+由\s+(\w+)组成', 'includes'),
            (r'(\w+)\s+分为\s+(\w+)', 'includes'),
            (r'(\w+)\s+包含于\s+(\w+)', 'belongs_to'),
            (r'(\w+)\s+基于\s+(\w+)', 'depends_on'),
            (r'(\w+)\s+利用\s+(\w+)', 'uses'),
            (r'(\w+)\s+通过\s+(\w+)', 'uses'),
            (r'(\w+)\s+保证\s+(\w+)', 'supports'),
            (r'(\w+)\s+提高\s+(\w+)', 'optimizes'),
            (r'(\w+)\s+降低\s+(\w+)', 'affects'),
            (r'(\w+)\s+防止\s+(\w+)', 'affects'),
            (r'(\w+)\s+解决\s+(\w+)', 'affects'),
            (r'(\w+)\s+处理\s+(\w+)', 'affects'),
            (r'(\w+)\s+提供\s+(\w+)', 'supports'),
            (r'(\w+)\s+允许\s+(\w+)', 'supports'),
            (r'(\w+)\s+禁止\s+(\w+)', 'affects'),
            (r'(\w+)\s+定义\s+(\w+)', 'includes'),
            (r'(\w+)\s+描述\s+(\w+)', 'includes'),
            (r'(\w+)\s+表示\s+(\w+)', 'includes'),
            (r'(\w+)\s+代表\s+(\w+)', 'includes'),
            (r'(\w+)\s+对应\s+(\w+)', 'includes'),
            (r'(\w+)\s+关联\s+(\w+)', 'includes'),
            (r'(\w+)\s+连接\s+(\w+)', 'includes'),
            (r'(\w+)\s+组合\s+(\w+)', 'includes'),
            (r'(\w+)\s+集成\s+(\w+)', 'includes'),
            
            # 新增关系模式
            (r'(\w+)\s+涉及\s+(\w+)', 'includes'),
            (r'(\w+)\s+涵盖\s+(\w+)', 'includes'),
            (r'(\w+)\s+覆盖\s+(\w+)', 'includes'),
            (r'(\w+)\s+包含\s+在\s+(\w+)中', 'belongs_to'),
            (r'(\w+)\s+存在于\s+(\w+)中', 'belongs_to'),
            (r'(\w+)\s+应用于\s+(\w+)', 'uses'),
            (r'(\w+)\s+适用于\s+(\w+)', 'uses'),
            (r'(\w+)\s+针对\s+(\w+)', 'affects'),
            (r'(\w+)\s+面向\s+(\w+)', 'affects'),
            (r'(\w+)\s+导致\s+(\w+)', 'affects'),
            (r'(\w+)\s+造成\s+(\w+)', 'affects'),
            (r'(\w+)\s+引发\s+(\w+)', 'affects'),
            (r'(\w+)\s+改善\s+(\w+)', 'optimizes'),
            (r'(\w+)\s+提升\s+(\w+)', 'optimizes'),
            (r'(\w+)\s+增强\s+(\w+)', 'optimizes'),
            (r'(\w+)\s+支持\s+\w+\s+(\w+)', 'supports'),
            (r'(\w+)\s+允许\s+\w+\s+(\w+)', 'supports'),
            (r'(\w+)\s+提供\s+\w+\s+(\w+)', 'supports'),
            
            # 数据库领域特定关系模式
            (r'(\w+)\s+语句', 'is_a'),
            (r'(\w+)\s+操作', 'is_a'),
            (r'(\w+)\s+命令', 'is_a'),
            (r'(\w+)\s+约束', 'is_a'),
            (r'(\w+)\s+索引', 'is_a'),
            (r'(\w+)\s+锁', 'is_a'),
            (r'(\w+)\s+故障', 'is_a'),
            (r'(\w+)\s+备份', 'is_a'),
            (r'(\w+)\s+恢复', 'is_a'),
            (r'(\w+)\s+安全性', 'is_a'),
            (r'(\w+)\s+并发', 'is_a'),
            (r'(\w+)\s+事务', 'is_a'),
            (r'(\w+)\s+模型', 'is_a'),
            (r'(\w+)\s+设计', 'is_a'),
            (r'(\w+)\s+规范化', 'is_a'),
            (r'(\w+)\s+范式', 'is_a'),
            (r'(\w+)\s+函数', 'is_a'),
            (r'(\w+)\s+存储', 'is_a'),
            (r'(\w+)\s+过程', 'is_a'),
            (r'(\w+)\s+触发器', 'is_a'),
            (r'(\w+)\s+视图', 'is_a'),
            (r'(\w+)\s+表', 'is_a'),
            (r'(\w+)\s+查询', 'is_a'),
            (r'(\w+)\s+优化', 'is_a'),
            (r'(\w+)\s+执行', 'is_a'),
            (r'(\w+)\s+计划', 'is_a'),
            (r'(\w+)\s+权限', 'is_a'),
            (r'(\w+)\s+授权', 'is_a'),
            (r'(\w+)\s+审计', 'is_a'),
            (r'(\w+)\s+加密', 'is_a'),
            (r'(\w+)\s+访问', 'is_a'),
            (r'(\w+)\s+控制', 'is_a'),
        ]
        
        for pattern, relation_type in relation_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) == 2:
                    entity1, entity2 = match
                    if entity1 in entities and entity2 in entities:
                        relations.append((entity1, relation_type, entity2))
        
        # 使用依存句法分析提高关系提取准确性
        if self.dependency_parser:
            try:
                # 对文本进行分句
                sentences = re.split('[。！？；]', text)
                for sentence in sentences:
                    if sentence.strip():
                        # 进行依存句法分析
                        parse_result = self.dependency_parser(sentence)
                        # 提取实体间的关系
                        for i, (word, pos, head, deprel) in enumerate(parse_result):
                            # 查找主谓宾关系
                            if deprel == 'nsubj':  # 主语
                                subject = word
                                # 查找谓语
                                for j, (w, p, h, d) in enumerate(parse_result):
                                    if h == i + 1 and d == 'root':  # 谓语
                                        predicate = w
                                        # 查找宾语
                                        for k, (w2, p2, h2, d2) in enumerate(parse_result):
                                            if h2 == j + 1 and d2 == 'obj':  # 宾语
                                                object_ = w2
                                                # 检查是否都是实体
                                                if subject in entities and object_ in entities:
                                                    # 根据谓语确定关系类型
                                                    if predicate in ['是', '属于', '为']:
                                                        relations.append((subject, 'is_a', object_))
                                                    elif predicate in ['包括', '包含', '涵盖', '覆盖']:
                                                        relations.append((subject, 'includes', object_))
                                                    elif predicate in ['有', '具备', '拥有']:
                                                        relations.append((subject, 'has_property', object_))
                                                    elif predicate in ['使用', '利用', '采用', '应用']:
                                                        relations.append((subject, 'uses', object_))
                                                    elif predicate in ['实现', '完成', '达成']:
                                                        relations.append((subject, 'implements', object_))
                                                    elif predicate in ['依赖', '依靠', '需要']:
                                                        relations.append((subject, 'depends_on', object_))
                                                    elif predicate in ['影响', '作用', '改变']:
                                                        relations.append((subject, 'affects', object_))
                                                    elif predicate in ['优化', '改善', '提升']:
                                                        relations.append((subject, 'optimizes', object_))
                                                    elif predicate in ['支持', '允许', '提供']:
                                                        relations.append((subject, 'supports', object_))
            except Exception as e:
                print(f"依存句法分析失败: {e}")
        
        # 数据库领域特定关系规则
        
        # ACID与四个特性的关系
        if 'ACID' in entities:
            acid_properties = ['原子性', '一致性', '隔离性', '持久性']
            for prop in acid_properties:
                if prop in entities:
                    relations.append(('ACID', 'includes', prop))
        
        # 范式之间的关系
        normal_forms = ['1NF', '2NF', '3NF', 'BCNF', '4NF', '5NF']
        for i in range(len(normal_forms) - 1):
            if normal_forms[i] in entities and normal_forms[i+1] in entities:
                relations.append((normal_forms[i+1], 'extends', normal_forms[i]))
        
        # SQL语句类型与SQL的关系
        sql_statements = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP', 'GRANT', 'REVOKE', 'COMMIT', 'ROLLBACK', 'TRUNCATE', 'RENAME', 'SAVEPOINT', 'MERGE', 'UPSERT', 'REPLACE']
        for stmt in sql_statements:
            if stmt in entities and 'SQL' in entities:
                relations.append(('SQL', 'includes', stmt))
        
        # 数据库系统与SQL的关系
        db_systems = ['MySQL', 'PostgreSQL', 'Oracle', 'SQL Server', 'SQLite', 'MongoDB', 'Redis', 'Elasticsearch', 'Cassandra', 'HBase', 'MariaDB', 'TiDB', 'OceanBase', 'PolarDB', 'GaussDB']
        for db in db_systems:
            if db in entities and 'SQL' in entities:
                relations.append((db, 'uses', 'SQL'))
        
        # 索引类型与索引的关系
        index_types = ['聚簇索引', '非聚簇索引', 'B树索引', '哈希索引', '全文索引', '空间索引', '位图索引', '倒排索引', '复合索引', '前缀索引', '唯一索引', '主键索引', '外键索引']
        for idx_type in index_types:
            if idx_type in entities and '索引' in entities:
                relations.append(('索引', 'includes', idx_type))
        
        # 事务隔离级别与事务的关系
        isolation_levels = ['读未提交', '读已提交', '可重复读', '串行化', 'READ UNCOMMITTED', 'READ COMMITTED', 'REPEATABLE READ', 'SERIALIZABLE']
        for level in isolation_levels:
            if level in entities and '事务' in entities:
                relations.append(('事务', 'includes', level))
        
        # 连接类型与连接的关系
        join_types = ['内连接', '外连接', '左连接', '右连接', '全连接', '自然连接', '交叉连接', '自连接', 'INNER JOIN', 'LEFT JOIN', 'RIGHT JOIN', 'FULL JOIN', 'CROSS JOIN', 'NATURAL JOIN']
        for join_type in join_types:
            if join_type in entities and '连接' in entities:
                relations.append(('连接', 'includes', join_type))
        
        # 完整性约束与约束的关系
        constraints = ['实体完整性', '参照完整性', '用户定义完整性', '主键约束', '外键约束', '唯一约束', '非空约束', '检查约束', '默认值约束']
        for constraint in constraints:
            if constraint in entities and '约束' in entities:
                relations.append(('约束', 'includes', constraint))
        
        # 函数类型与函数的关系
        functions = ['聚合函数', '字符串函数', '数字函数', '日期函数', '转换函数', '窗口函数', '分析函数', '系统函数', '自定义函数']
        for func in functions:
            if func in entities and '函数' in entities:
                relations.append(('函数', 'includes', func))
        
        # 具体函数与函数类型的关系
        aggregate_functions = ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN', 'GROUP_CONCAT', 'STRING_AGG']
        for func in aggregate_functions:
            if func in entities and '聚合函数' in entities:
                relations.append(('聚合函数', 'includes', func))
        
        string_functions = ['SUBSTRING', 'CONCAT', 'LENGTH', 'TRIM', 'UPPER', 'LOWER']
        for func in string_functions:
            if func in entities and '字符串函数' in entities:
                relations.append(('字符串函数', 'includes', func))
        
        # 备份类型与备份的关系
        backups = ['完全备份', '增量备份', '差异备份']
        for backup in backups:
            if backup in entities and '备份' in entities:
                relations.append(('备份', 'includes', backup))
        
        # 故障类型与故障的关系
        failures = ['系统故障', '介质故障', '事务故障', '软故障', '硬故障', '网络故障', '电源故障']
        for failure in failures:
            if failure in entities and '故障' in entities:
                relations.append(('故障', 'includes', failure))
        
        # 锁类型与锁的关系
        locks = ['共享锁', '排他锁', '行锁', '表锁', '页锁', '间隙锁', '临键锁', '意向锁']
        for lock in locks:
            if lock in entities and '锁' in entities:
                relations.append(('锁', 'includes', lock))
        
        # 模型类型与模型的关系
        models = ['关系模型', '层次模型', '网状模型', '面向对象模型', 'ER模型', 'EER模型', '对象关系模型']
        for model in models:
            if model in entities and '模型' in entities:
                relations.append(('模型', 'includes', model))
        
        # 范式与规范化的关系
        if '规范化' in entities:
            for nf in ['1NF', '2NF', '3NF', 'BCNF', '4NF', '5NF']:
                if nf in entities:
                    relations.append(('规范化', 'includes', nf))
        
        # 数据库设计阶段与数据库设计的关系
        design_phases = ['需求分析', '概念设计', '逻辑设计', '物理设计', '实施', '维护']
        if '数据库设计' in entities:
            for phase in design_phases:
                if phase in entities:
                    relations.append(('数据库设计', 'includes', phase))
        
        # 并发控制技术与并发控制的关系
        concurrency_techniques = ['锁机制', '时间戳', '乐观并发控制', '悲观并发控制', '多版本并发控制']
        if '并发控制' in entities:
            for technique in concurrency_techniques:
                if technique in entities:
                    relations.append(('并发控制', 'includes', technique))
        
        # 恢复技术与恢复的关系
        recovery_techniques = ['日志', '备份', '检查点', '镜像', '复制']
        if '恢复' in entities:
            for technique in recovery_techniques:
                if technique in entities:
                    relations.append(('恢复', 'includes', technique))
        
        # 数据库安全性措施与数据库安全性的关系
        security_measures = ['授权', '审计', '加密', '访问控制', '视图', '存储过程', '触发器']
        if '数据库安全性' in entities:
            for measure in security_measures:
                if measure in entities:
                    relations.append(('数据库安全性', 'includes', measure))
        
        # 存储引擎与数据库的关系
        storage_engines = ['InnoDB', 'MyISAM', 'Memory', 'NDB', 'Archive', 'Blackhole', 'CSV', 'Federated', 'Merge']
        if '数据库' in entities:
            for engine in storage_engines:
                if engine in entities:
                    relations.append(('数据库', 'includes', engine))
        
        # 数据类型与数据库的关系
        data_types = ['INT', 'INTEGER', 'VARCHAR', 'CHAR', 'TEXT', 'DATE', 'TIME', 'DATETIME', 'TIMESTAMP', 'BOOLEAN', 'FLOAT', 'DOUBLE', 'DECIMAL', 'NUMERIC', 'BLOB', 'CLOB', 'JSON', 'XML', 'BIGINT', 'SMALLINT', 'TINYINT', 'ENUM', 'SET']
        if '数据库' in entities:
            for data_type in data_types:
                if data_type in entities:
                    relations.append(('数据库', 'includes', data_type))
        
        # SQL子句与SQL的关系
        sql_clauses = ['FROM', 'WHERE', 'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT', 'OFFSET', 'JOIN', 'ON', 'USING', 'AS', 'DISTINCT', 'TOP', 'ALL', 'ANY', 'SOME', 'LIKE', 'IN', 'BETWEEN', 'IS NULL', 'IS NOT NULL', 'EXISTS', 'NOT EXISTS', 'UNION', 'UNION ALL', 'INTERSECT', 'EXCEPT', 'MINUS', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'COALESCE', 'NULLIF']
        if 'SQL' in entities:
            for clause in sql_clauses:
                if clause in entities:
                    relations.append(('SQL', 'includes', clause))
        
        # 数据库系统组件与数据库系统的关系
        db_components = ['DBMS', '数据库', '表', '视图', '索引', '存储过程', '触发器', '函数', '游标', '事务', '日志', '备份', '恢复', '安全', '并发控制']
        if '数据库系统' in entities:
            for component in db_components:
                if component in entities:
                    relations.append(('数据库系统', 'includes', component))
        
        # 新增数据库领域特定关系规则
        
        # 数据库架构与数据库的关系
        db_architectures = ['集中式', '分布式', '客户机-服务器', '主从架构', '集群架构', '云数据库']
        if '数据库' in entities:
            for architecture in db_architectures:
                if architecture in entities:
                    relations.append(('数据库', 'includes', architecture))
        
        # 数据库操作与数据库的关系
        db_operations = ['查询', '插入', '更新', '删除', '创建', '修改', '删除', '备份', '恢复', '优化']
        if '数据库' in entities:
            for operation in db_operations:
                if operation in entities:
                    relations.append(('数据库', 'includes', operation))
        
        # 数据库性能指标与数据库的关系
        performance_metrics = ['响应时间', '吞吐量', '并发数', '资源利用率', '可用性']
        if '数据库' in entities:
            for metric in performance_metrics:
                if metric in entities:
                    relations.append(('数据库', 'has_property', metric))
        
        # 数据库安全威胁与数据库安全性的关系
        security_threats = ['SQL注入', '权限提升', '数据泄露', '拒绝服务', '恶意攻击']
        if '数据库安全性' in entities:
            for threat in security_threats:
                if threat in entities:
                    relations.append(('数据库安全性', 'affects', threat))
        
        # 数据库管理工具与数据库的关系
        db_tools = ['phpMyAdmin', 'MySQL Workbench', 'pgAdmin', 'SQL Server Management Studio', 'Oracle SQL Developer']
        if '数据库' in entities:
            for tool in db_tools:
                if tool in entities:
                    relations.append(('数据库', 'uses', tool))
        
        # 数据库开发语言与数据库的关系
        db_languages = ['SQL', 'PL/SQL', 'T-SQL', 'PL/pgSQL', 'NoSQL']
        if '数据库' in entities:
            for language in db_languages:
                if language in entities:
                    relations.append(('数据库', 'uses', language))
        
        # 数据建模工具与数据库设计的关系
        modeling_tools = ['ERwin', 'PowerDesigner', 'MySQL Workbench', 'draw.io', 'Lucidchart']
        if '数据库设计' in entities:
            for tool in modeling_tools:
                if tool in entities:
                    relations.append(('数据库设计', 'uses', tool))
        
        # 新增数据库领域专业知识关系规则
        
        # 数据库安全与数据库的关系
        security_aspects = ['认证', '授权', '审计', '加密', '访问控制', '数据脱敏', '安全策略', '安全审计', '安全漏洞', '安全补丁']
        if '数据库' in entities:
            for aspect in security_aspects:
                if aspect in entities:
                    relations.append(('数据库', 'has_property', aspect))
        
        # 数据库性能优化与数据库的关系
        performance_optimizations = ['查询优化', '索引优化', '存储优化', '内存优化', '并发优化', 'IO优化', '网络优化', '参数调优', 'SQL调优', '执行计划优化']
        if '数据库' in entities:
            for optimization in performance_optimizations:
                if optimization in entities:
                    relations.append(('数据库', 'has_property', optimization))
        
        # 数据库运维与数据库的关系
        operations_aspects = ['监控', '告警', '备份', '恢复', '迁移', '升级', '扩容', '缩容', '维护', '故障排查']
        if '数据库' in entities:
            for aspect in operations_aspects:
                if aspect in entities:
                    relations.append(('数据库', 'has_property', aspect))
        
        # 数据库开发与数据库的关系
        development_aspects = ['SQL开发', '存储过程开发', '触发器开发', '函数开发', '视图开发', '索引设计', '表设计', '数据模型设计', 'ETL开发', '报表开发']
        if '数据库' in entities:
            for aspect in development_aspects:
                if aspect in entities:
                    relations.append(('数据库', 'has_property', aspect))
        
        # 数据库架构与数据库系统的关系
        architecture_patterns = ['分层架构', '微服务架构', '服务导向架构', '事件驱动架构', '数据仓库架构', '数据湖架构', '数据中台架构']
        if '数据库系统' in entities:
            for pattern in architecture_patterns:
                if pattern in entities:
                    relations.append(('数据库系统', 'includes', pattern))
        
        # 数据库技术与数据库的关系
        db_technologies = ['分布式数据库', '内存数据库', '时序数据库', '图数据库', '文档数据库', '列存数据库', '键值数据库', '多模型数据库', '云数据库', '边缘数据库']
        if '数据库' in entities:
            for technology in db_technologies:
                if technology in entities:
                    relations.append(('数据库', 'includes', technology))
        
        # 数据库标准与数据库的关系
        db_standards = ['SQL标准', 'ACID标准', 'ANSI标准', 'ISO标准', 'ODBC标准', 'JDBC标准', 'ORM标准', '数据模型标准', '安全标准', '性能标准']
        if '数据库' in entities:
            for standard in db_standards:
                if standard in entities:
                    relations.append(('数据库', 'uses', standard))
        
        # 数据库厂商与数据库产品的关系
        db_vendors = {
            'Oracle': ['Oracle Database', 'Oracle MySQL', 'Oracle NoSQL Database'],
            'Microsoft': ['SQL Server', 'Azure SQL Database', 'SQL Azure'],
            'IBM': ['DB2', 'Informix', 'Db2 Warehouse'],
            'PostgreSQL Global Development Group': ['PostgreSQL'],
            'MySQL AB': ['MySQL'],
            'MongoDB Inc.': ['MongoDB'],
            'Redis Labs': ['Redis'],
            'Elastic': ['Elasticsearch'],
            'Apache Software Foundation': ['HBase', 'Cassandra', 'CouchDB'],
            'Amazon': ['Amazon RDS', 'Amazon Aurora', 'DynamoDB'],
            'Google': ['BigQuery', 'Cloud SQL', 'Firestore'],
            'Alibaba': ['OceanBase', 'PolarDB', 'AnalyticDB'],
            'Tencent': ['TDSQL', 'CDB', 'TBase'],
            'Baidu': ['Baidu Cloud Database', 'BOS'],
        }
        for vendor, products in db_vendors.items():
            if vendor in entities:
                for product in products:
                    if product in entities:
                        relations.append((vendor, 'produces', product))
        
        # 数据库概念与数据库的关系
        db_concepts = ['数据', '信息', '元数据', '数据模型', '数据结构', '数据类型', '数据完整性', '数据一致性', '数据可靠性', '数据安全性']
        if '数据库' in entities:
            for concept in db_concepts:
                if concept in entities:
                    relations.append(('数据库', 'includes', concept))
        
        # 数据库理论与数据库的关系
        db_theories = ['关系代数', '关系演算', '函数依赖', '多值依赖', '连接依赖', '规范化理论', '并发控制理论', '恢复理论', '查询优化理论', '事务理论']
        if '数据库' in entities:
            for theory in db_theories:
                if theory in entities:
                    relations.append(('数据库', 'uses', theory))
        
        # 去重关系
        unique_relations = []
        seen = set()
        for rel in relations:
            rel_tuple = (rel[0], rel[1], rel[2])
            if rel_tuple not in seen:
                seen.add(rel_tuple)
                unique_relations.append(rel)
        
        return unique_relations
    
    def analyze_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """分析PDF文件
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            分析结果，包含实体和关系
        """
        print(f"分析文件: {pdf_path}")
        text = self.extract_text_from_pdf(pdf_path)
        
        if not text:
            return {'entities': [], 'relations': []}
        
        entities = self.extract_entities(text)
        relations = self.extract_relations(text, entities)
        
        print(f"提取到 {len(entities)} 个实体")
        print(f"提取到 {len(relations)} 个关系")
        
        return {
            'entities': list(entities),
            'relations': relations
        }
    
    def analyze_directory(self, directory: str) -> Dict[str, Any]:
        """分析目录中的所有PDF文件
        
        Args:
            directory: 目录路径
            
        Returns:
            分析结果，包含所有文件的实体和关系
        """
        all_entities = set()
        all_relations = []
        
        for root, dirs, files in os.walk(directory):
            for file in files:
                if file.endswith('.pdf'):
                    pdf_path = os.path.join(root, file)
                    result = self.analyze_pdf(pdf_path)
                    all_entities.update(result['entities'])
                    all_relations.extend(result['relations'])
        
        # 去重关系
        unique_relations = []
        seen = set()
        for rel in all_relations:
            rel_tuple = (rel[0], rel[1], rel[2])
            if rel_tuple not in seen:
                seen.add(rel_tuple)
                unique_relations.append(rel)
        
        print(f"\n总分析结果:")
        print(f"总实体数: {len(all_entities)}")
        print(f"总关系数: {len(unique_relations)}")
        
        return {
            'entities': list(all_entities),
            'relations': unique_relations
        }

def main():
    """主函数"""
    # 定义PDF文件目录
    pdf_directories = [
        os.path.join(project_root, 'api', 'courseware'),
        os.path.join(project_root, 'frontend', 'courseware')
    ]
    
    analyzer = PDFAnalyzer()
    
    for directory in pdf_directories:
        if os.path.exists(directory):
            print(f"\n分析目录: {directory}")
            result = analyzer.analyze_directory(directory)
            
            # 保存结果
            output_file = os.path.join(project_root, f'pdf_analysis_{os.path.basename(directory)}.json')
            import json
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"分析结果保存到: {output_file}")
        else:
            print(f"目录不存在: {directory}")

if __name__ == "__main__":
    main()
