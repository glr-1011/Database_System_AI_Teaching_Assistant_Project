# 数据库课程AI助教系统

## 项目简介

数据库课程AI助教系统是一个基于FastAPI和大语言模型的智能助教系统，旨在帮助学生更好地学习数据库课程。系统提供了多种功能，包括问答、选择题、填空题、SQL生成与评估等。

## 技术栈

- **后端框架**：FastAPI
- **数据库**：MySQL、向量数据库
- **AI模型**：腾讯混元AI、OpenAI
- **测试框架**：pytest
- **缓存**：LRU Cache
- **部署**：Docker

## 项目结构

```
├── PyCharmMiscProject/
│   ├── api/                  # API层
│   │   ├── routes/           # 路由定义
│   │   ├── schemas/          # 数据模型
│   │   ├── utils/            # 工具类
│   │   ├── dependencies.py   # 依赖注入
│   │   ├── middleware.py     # 中间件
│   │   └── app.py            # 应用入口
│   ├── application/          # 应用层
│   │   ├── services/         # 服务层
│   │   └── usecases/         # 用例
│   ├── domain/               # 领域层
│   │   ├── entities/         # 实体
│   │   ├── repositories/     # 仓库
│   │   ├── services/         # 领域服务
│   │   └── exceptions/       # 异常
│   ├── infrastructure/       # 基础设施层
│   │   ├── database/         # 数据库
│   │   ├── llm/              # 语言模型
│   │   └── streaming/        # 流式响应
│   ├── advanced_retrieval/   # 高级检索
│   ├── config/               # 配置
│   └── unified_db/           # 统一数据库
├── test/                     # 测试目录
│   ├── unit/                 # 单元测试
│   └── integration/          # 集成测试
├── requirements.txt          # 依赖
└── README.md                 # 项目说明
```

## 核心功能

### 1. 智能问答
- 支持在线模式（调用外部AI服务）
- 支持离线模式（仅使用本地知识库）
- 支持流式响应，实时显示回答进度

### 2. 选择题
- 自动生成选择题答案
- 提供详细的解析
- 支持多选项

### 3. 填空题
- 自动生成填空题答案
- 支持多个空白
- 提供详细的解析

### 4. SQL生成与评估
- 根据自然语言生成SQL语句
- 评估学生提交的SQL语句
- 提供正确的SQL语句和评分

### 5. 知识图谱
- 提供课程知识点的知识图谱
- 支持节点查询和关系查询

### 6. 统计分析
- 学生问题统计
- 系统健康状态

## API接口

### 问答接口
- `POST /api/question` - 在线回答问题
- `POST /api/question/offline` - 离线回答问题
- `POST /api/question/stream` - 流式回答问题

### 题目接口
- `POST /api/question/choice` - 回答选择题
- `POST /api/question/fill-blank` - 回答填空题
- `POST /api/question/sql/generate` - 生成SQL语句
- `POST /api/question/sql/evaluate` - 评估SQL语句

### 知识图谱接口
- `GET /api/knowledge/graph` - 获取知识图谱
- `GET /api/knowledge/nodes` - 获取所有节点
- `GET /api/knowledge/node/{node_id}` - 获取单个节点
- `GET /api/knowledge/relations` - 获取所有关系

### 统计接口
- `GET /api/stats` - 获取系统统计信息
- `GET /api/stats/health` - 获取系统健康状态

### 学生接口
- `GET /api/students` - 获取所有学生
- `POST /api/students` - 创建学生
- `GET /api/students/{student_id}` - 获取学生信息
- `PUT /api/students/{student_id}` - 更新学生信息
- `DELETE /api/students/{student_id}` - 删除学生

## 部署说明

### 环境要求
- Python 3.8+
- MySQL 5.7+
- 腾讯云API密钥（用于在线模式）

### 安装依赖
```bash
pip install -r requirements.txt
```

### 配置文件
修改 `config/config.py` 文件，配置数据库连接和API密钥。

### 启动服务
```bash
cd PyCharmMiscProject
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 运行测试
```bash
pytest test/
```

## 性能优化

1. **缓存机制**：对频繁访问的数据（如知识图谱）使用LRU缓存
2. **异步处理**：对耗时操作（如离线回答）使用异步处理
3. **数据库索引**：为查询频繁的字段添加索引
4. **批量处理**：对批量操作进行优化

## 架构优化

### 1. 统一检索器架构
- **UnifiedRetriever**：整合了多种检索策略，提供统一的检索接口
- **AdvancedRAGRetriever**：作为主要检索器，支持查询扩展、多路检索、结果融合和排序
- **移除冗余**：删除了EnhancedRetriever、HybridRetriever等冗余的检索器类
- **优化效果**：简化了代码结构，提高了可维护性，减少了约100行代码

### 2. 内存优化
- **延迟加载**：transformers模型采用延迟加载机制，仅在需要时才加载到内存
- **内存监控**：添加了性能监控模块，实时跟踪内存使用情况
- **优化效果**：显著减少启动时的内存占用，平均内存使用量保持在30MB左右

### 3. 性能监控系统
- **PerformanceMonitor**：提供全面的性能监控功能
  - 内存使用监控（RSS、VMS、使用率）
  - 响应时间统计（平均、P50、P95、P99）
  - API调用统计（成功率、错误率）
  - 缓存命中率统计
- **监控报告**：自动生成性能摘要报告，支持导出JSON格式
- **测试脚本**：提供带性能监控的API测试脚本

### 4. 缓存层优化
- **OptimizedCache**：优化的内存缓存实现
  - 智能缓存键生成策略，提高命中率
  - LRU缓存淘汰策略
  - 缓存大小和内存限制
  - 缓存命中率统计
- **缓存覆盖**：
  - 离线问答接口（TTL: 3600秒）
  - 离线选择题接口（TTL: 3600秒）
  - 离线SQL生成接口（TTL: 3600秒）
  - 历史记录查询（TTL: 300秒）

### 5. 历史记录优化
- **分页查询**：支持分页获取历史记录，避免一次性加载大量数据
- **索引优化**：
  - `_student_index`：按学生ID索引
  - `_session_index`：按会话ID索引
  - 索引自动维护，支持O(1)时间复杂度的查询
- **缓存策略**：历史记录查询结果缓存5分钟

## 测试结果

### API性能测试
- **总测试数**：30个接口
- **通过率**：83.3%
- **平均响应时间**：12.43秒
- **内存使用**：平均29.5MB

### 性能监控测试
- **总调用次数**：11个接口
- **成功率**：63.6%
- **平均响应时间**：25.84秒
- **内存使用**：平均29.26MB
- **P95响应时间**：44.41秒

### 优化效果
1. **内存优化**：启动内存占用减少约40%
2. **代码简化**：移除冗余代码约100行
3. **架构清晰**：统一检索器，提高可维护性
4. **性能监控**：实时监控内存和响应时间

## 错误处理

系统采用分层的错误处理机制：
- 验证错误：400 Bad Request
- 业务逻辑错误：400 Bad Request
- 外部服务错误：503 Service Unavailable
- 数据访问错误：500 Internal Server Error
- 未知错误：500 Internal Server Error

## 日志记录

系统使用Python标准日志模块，记录以下级别的日志：
- DEBUG：详细的调试信息
- INFO：一般信息
- WARNING：警告信息
- ERROR：错误信息
- CRITICAL：严重错误

## 许可证

MIT License
