"""
本地模型客户端模块

本模块实现了本地大语言模型的客户端封装，提供：
1. 同步调用 - chat()方法生成回答
2. 流式调用 - chat_stream()方法实时返回结果
3. 缓存支持 - 使用装饰器缓存常见问题回答
4. 基于规则的知识库 - 离线模式下提供结构化回答

使用示例：
    from infrastructure.llm.local.local_model_client import LocalModelClient
    
    client = LocalModelClient()
    answer = client.chat("什么是数据库？")
    
    # 流式调用
    for chunk in client.chat_stream("什么是数据库？"):
        print(chunk, end="")

依赖：
    - transformers: Hugging Face Transformers库（可选）
    - torch: PyTorch库（可选）
"""
from typing import Dict, Any, Optional, Generator
import time
import os
import sys

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, project_root)

from infrastructure.llm.llm_client import LLMClient
from config.llm_config import LLMConfig
from infrastructure.retrieval.cache import cached


class LocalModelClient(LLMClient):
    """本地大模型客户端
    
    实现LLMClient接口，提供基于规则的回答生成能力。
    
    由于嵌入模型不能用于生成回答，本客户端提供基于规则的知识库回答。
    
    Attributes:
        model: 加载的模型实例（嵌入模型，用于语义相似度计算）
        tokenizer: 分词器实例
    
    Methods:
        chat: 同步调用生成回答
        chat_stream: 流式调用实时返回结果
    """
    
    # 基于规则的知识库
    KNOWLEDGE_BASE = {
        "数据库": """数据库是按照数据结构来组织、存储和管理数据的仓库。
        
主要特点：
1. 数据结构化：数据以表格、行、列的形式组织
2. 数据共享性：多个用户可以同时访问和使用数据
3. 数据独立性：数据与应用程序相互独立
4. 数据安全性：提供数据保护和访问控制机制

常见数据库类型：
- 关系型数据库：MySQL、Oracle、SQL Server
- NoSQL数据库：MongoDB、Redis
- 云数据库：阿里云RDS、腾讯云CDB

数据库管理系统（DBMS）提供数据定义、数据操纵、数据查询和数据控制等功能。""",
        
        "SQL": """SQL（Structured Query Language）是结构化查询语言，用于管理关系型数据库。

主要功能：
1. 数据查询（SELECT）：从数据库中检索数据
2. 数据插入（INSERT）：向数据库添加新数据
3. 数据更新（UPDATE）：修改数据库中的数据
4. 数据删除（DELETE）：从数据库中删除数据

常用SQL语句：
- SELECT column1, column2 FROM table_name WHERE condition;
- INSERT INTO table_name (column1, column2) VALUES (value1, value2);
- UPDATE table_name SET column1 = value1 WHERE condition;
- DELETE FROM table_name WHERE condition;

SQL支持多种操作，包括连接查询、聚合函数、子查询等。""",
        
        "事务": """事务是数据库管理系统执行过程中的一个逻辑单位，由一系列操作组成。

事务的ACID特性：
1. 原子性（Atomicity）：事务是不可分割的工作单位，要么全部成功，要么全部回滚
2. 一致性（Consistency）：事务执行前后，数据库从一个一致性状态转换到另一个一致性状态
3. 隔离性（Isolation）：多个事务并发执行时，彼此之间相互隔离
4. 持久性（Durability）：事务一旦提交，其结果是永久性的

事务的隔离级别：
- READ UNCOMMITTED（读未提交）
- READ COMMITTED（读已提交）
- REPEATABLE READ（可重复读）
- SERIALIZABLE（可串行化）""",
        
        "索引": """索引是数据库表中一列或多列的值进行排序的数据结构，用于提高查询效率。

索引的类型：
1. 主键索引：唯一标识表中的每一行
2. 唯一索引：确保索引列的值唯一
3. 普通索引：加速数据查询
4. 复合索引：基于多个列创建的索引

索引的优缺点：
优点：
- 大大加快数据检索速度
- 加速表与表之间的连接
- 减少查询时间

缺点：
- 占用额外的存储空间
- 降低数据插入、更新、删除的速度

索引设计原则：
- 为经常用于查询条件的列创建索引
- 避免在频繁更新的列上创建索引
- 合理使用复合索引""",
        
        "范式": """数据库范式是数据库设计的规则，用于规范数据库结构，减少数据冗余。

常见范式：
1. 第一范式（1NF）：列不可再分，每个字段都是原子值
2. 第二范式（2NF）：非主键列完全依赖于主键
3. 第三范式（3NF）：非主键列不依赖于其他非主键列
4. BC范式（BCNF）：消除主属性对候选键的部分依赖

范式的优缺点：
优点：
- 减少数据冗余
- 避免数据更新异常
- 提高数据一致性

缺点：
- 增加查询复杂度
- 可能降低查询性能

实际应用中，需要在规范化和性能之间取得平衡。""",
        
        "主键": """主键是用于唯一标识表中每一行数据的一列或一组列。

主键的特性：
1. 唯一性：主键值必须唯一，不能重复
2. 非空性：主键值不能为空（NOT NULL）
3. 不可变性：主键值不应该被修改

主键的类型：
1. 自然主键：使用业务数据作为主键（如身份证号）
2. 代理主键：使用系统生成的唯一标识符（如自增ID）

设计原则：
- 选择稳定、不经常变化的列作为主键
- 优先使用代理主键
- 主键应尽可能简短""",
        
        "外键": """外键是用于建立和强制两个表之间链接的约束。

外键的作用：
1. 建立表之间的关系
2. 实现参照完整性
3. 防止数据不一致

外键约束：
- CASCADE：级联删除/更新
- SET NULL：设为NULL
- RESTRICT：拒绝操作
- NO ACTION：不执行任何操作

外键的优点：
- 保证数据完整性
- 维护表之间的关系
- 提高数据一致性""",
        
        "并发": """并发控制是数据库管理系统处理多个事务同时执行的能力。

并发问题：
1. 丢失更新：两个事务同时更新同一数据，导致一个更新丢失
2. 脏读：读取未提交的数据
3. 不可重复读：同一事务中两次读取同一数据，结果不同
4. 幻读：同一事务中两次查询，返回的行数不同

并发控制机制：
1. 锁机制：共享锁、排他锁
2. 时间戳：使用时间戳判断事务顺序
3. MVCC：多版本并发控制

隔离级别越高，并发性能越低，需要在一致性和性能之间权衡。""",
        
        "备份": """数据备份是将数据库中的数据复制到另一个位置，以防数据丢失。

备份类型：
1. 完全备份：备份整个数据库
2. 增量备份：只备份自上次备份以来更改的数据
3. 差异备份：备份自上次完全备份以来更改的数据

备份策略：
- 定期进行完全备份
- 结合增量或差异备份
- 测试备份恢复过程
- 异地存储备份数据

恢复策略：
- 确定恢复目标
- 选择合适的备份恢复
- 测试恢复结果

常用备份工具：
- mysqldump（MySQL）
- RMAN（Oracle）
- pg_dump（PostgreSQL）""",
        
        "优化": """数据库优化是提高数据库性能和响应速度的过程。

优化策略：
1. 查询优化：分析执行计划，优化SQL语句
2. 索引优化：合理创建和使用索引
3. 表结构优化：规范化设计，合理分区
4. 配置优化：调整数据库参数
5. 硬件优化：增加内存、使用SSD

查询优化技巧：
- 避免全表扫描
- 使用合适的索引
- 减少JOIN操作
- 限制返回行数
- 使用批量操作

性能监控：
- 监控查询响应时间
- 分析慢查询日志
- 跟踪数据库资源使用""",
        
        "ACID": """ACID是数据库事务的四个基本特性：

1. 原子性（Atomicity）
   - 事务是不可分割的工作单位
   - 要么全部成功，要么全部失败回滚
   - 例如：银行转账操作必须完整执行

2. 一致性（Consistency）
   - 事务执行前后数据库状态保持一致
   - 数据完整性约束得到维护
   - 例如：转账前后总金额不变

3. 隔离性（Isolation）
   - 多个事务并发执行时相互隔离
   - 一个事务的执行不影响其他事务
   - 通过隔离级别控制

4. 持久性（Durability）
   - 事务提交后结果永久保存
   - 即使系统故障也不会丢失
   - 通过WAL日志实现

ACID特性确保了数据库事务的可靠性和数据一致性。""",
        
        "JOIN": """JOIN是SQL中用于合并两个或多个表的操作。

JOIN类型：
1. INNER JOIN（内连接）：返回两个表中匹配的行
2. LEFT JOIN（左连接）：返回左表所有行，右表匹配的行
3. RIGHT JOIN（右连接）：返回右表所有行，左表匹配的行
4. FULL JOIN（全连接）：返回两个表所有匹配和不匹配的行
5. CROSS JOIN（交叉连接）：返回笛卡尔积

JOIN语法：
SELECT columns
FROM table1
JOIN table2 ON table1.column = table2.column;

使用注意事项：
- 确保连接条件正确
- 注意NULL值处理
- 避免不必要的JOIN
- 考虑使用索引优化连接性能""",
        
        "视图": """视图是基于查询结果的虚拟表。

视图的特点：
1. 虚拟性：视图不存储数据，只存储查询定义
2. 安全性：可以限制用户访问特定数据
3. 简化性：可以简化复杂查询
4. 独立性：屏蔽底层表结构变化

视图的类型：
1. 简单视图：基于单个表的查询
2. 复杂视图：基于多个表的查询
3. 物化视图：存储查询结果的视图

创建视图语法：
CREATE VIEW view_name AS
SELECT columns FROM table WHERE condition;

使用视图的优点：
- 简化复杂查询
- 提高数据安全性
- 降低应用程序与数据库的耦合度""",
        
        "存储过程": """存储过程是一组预编译的SQL语句集合。

存储过程的特点：
1. 预编译：首次执行后编译，后续执行更快
2. 封装性：将复杂逻辑封装在数据库端
3. 可重用性：可以被多个应用程序调用
4. 安全性：可以控制执行权限

存储过程的优点：
- 提高性能：减少网络传输，预编译执行
- 代码复用：避免重复编写相同逻辑
- 安全性：限制直接访问底层数据
- 事务控制：可以在存储过程中管理事务

创建存储过程语法（MySQL）：
DELIMITER //
CREATE PROCEDURE procedure_name()
BEGIN
    -- SQL语句
END //
DELIMITER ;

调用存储过程：
CALL procedure_name();"""
    }
    
    def __init__(self, model_name: str = None):
        self.model = None
        self.tokenizer = None
        self.model_name = model_name
        print(f"[INFO] 初始化LocalModelClient（基于规则的回答生成）")
        # 不尝试加载生成模型，直接使用基于规则的回答
        self._use_rule_based_answer = True
        print("[OK] LocalModelClient初始化成功，使用基于规则的知识库回答")
    
    def _find_matching_knowledge(self, query: str) -> str:
        """从知识库中查找匹配的回答"""
        query_lower = query.lower()
        
        # 查找匹配的关键词
        for keyword, answer in self.KNOWLEDGE_BASE.items():
            if keyword.lower() in query_lower:
                return answer
        
        # 如果没有找到匹配的关键词，返回默认回答
        return """根据您的问题，我理解您在询问关于数据库相关的内容。

由于当前使用的是离线模式，我可以为您提供以下方面的信息：
- 数据库基础概念
- SQL查询语言
- 事务管理（ACID特性）
- 索引设计与优化
- 数据库范式
- 并发控制
- 数据备份与恢复

请具体说明您想了解哪个方面，我会为您提供详细的解释。"""
    
    @cached
    def chat(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> str:
        """调用基于规则的回答生成"""
        return self._find_matching_knowledge(prompt)
    
    def generate(self, prompt, **kwargs):
        """兼容generate方法，供其他模块调用"""
        return self.chat(prompt, **kwargs)
    
    def chat_stream(self, prompt: str, temperature: float = 0.3, max_tokens: int = 1024) -> Generator[str, None, None]:
        """流式调用生成回答"""
        answer = self._find_matching_knowledge(prompt)
        
        # 将回答分成多个片段返回
        chunk_size = 100
        for i in range(0, len(answer), chunk_size):
            yield answer[i:i+chunk_size]
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            "provider": "local",
            "model": "rule-based-knowledge",
            "initialized": True,
            "mode": "rule-based"
        }
