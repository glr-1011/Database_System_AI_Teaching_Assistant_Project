
# 数据库系统 AI 教学助手 (Database System AI Teaching Assistant)

基于 **FastAPI + 腾讯混元大模型 + RAG 检索增强生成** 的智能教学辅助系统，专为《数据库系统》课程设计，提供智能问答、自动出题、SQL 生成与评估、知识图谱等全方位教学支持。

---

## 核心功能

| 模块 | 功能 |
| ------ | ------ |
| **智能问答** | 在线 / 离线 / 流式三种模式，基于 RAG 检索增强，精准回答数据库课程问题 |
| **选择题** | AI 自动生成选择题，附带详细解析，支持按章节筛选 |
| **填空题** | 自动生成填空题，支持多空，提供解析 |
| **SQL 生成与评估** | 自然语言 → SQL 语句生成；对学生提交的 SQL 进行评分和纠错 |
| **知识图谱** | 课程知识点图谱可视化，支持节点查询、关系查询、分类检索 |
| **学生管理** | 学生信息 CRUD、对话历史、答题记录、收藏管理 |
| **统计分析** | 系统健康监控、API 调用统计、缓存命中率 |

---

## 技术架构

```bash
┌─────────────────────────────────────────────────────┐
│                    前端 (HTML/CSS/JS)                │
├─────────────────────────────────────────────────────┤
│                  FastAPI 应用层 (api/)               │
│  ┌──────────┬──────────┬──────────┬──────────────┐  │
│  │ 路由层   │ 中间件   │ 依赖注入  │ 异常处理     │  │
│  └──────────┴──────────┴──────────┴──────────────┘  │
├─────────────────────────────────────────────────────┤
│              业务逻辑层 (application/)               │
│  ┌──────────────────────┬────────────────────────┐  │
│  │  Services (服务层)   │  Use Cases (用例层)    │  │
│  └──────────────────────┴────────────────────────┘  │
├─────────────────────────────────────────────────────┤
│                 领域层 (domain/)                     │
│  ┌──────────┬──────────┬──────────┬──────────────┐  │
│  │ 实体     │ 仓库接口 │ 领域服务  │ 异常定义     │  │
│  └──────────┴──────────┴──────────┴──────────────┘  │
├─────────────────────────────────────────────────────┤
│            基础设施层 (infrastructure/)              │
│  ┌─────────┬──────────┬───────────┬─────────────┐   │
│  │ 数据库   │ LLM 调用 │ 流式响应   │ 缓存        │   │
│  └─────────┴──────────┴───────────┴─────────────┘   │
├─────────────────────────────────────────────────────┤
│            高级检索模块 (advanced_retrieval/)        │
│  ┌──────────────────────────────────────────────┐   │
│  │ 查询扩展 → 多路检索 → 结果融合 → 精排(LTR)    │   │
│  └──────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────┘

```bash

**技术栈：**
- **后端框架**：FastAPI + Uvicorn
- **AI 模型**：腾讯混元大模型 (hunyuan-pro)
- **向量数据库**：ChromaDB
- **嵌入模型**：BAAI/bge-m3（多语言）
- **NLP**：spaCy + NLTK
- **数据库**：MySQL + SQLite
- **缓存**：LRU Cache

---

## 📁 项目结构

```bash
PyCharmMiscProject/
├── api/                        # FastAPI 应用层
│   ├── app.py                  # 应用入口
│   ├── routes/                 # API 路由（问题、知识图谱、学生等）
│   ├── schemas/                # Pydantic 数据模型
│   ├── middleware/             # 中间件
│   ├── dependencies.py         # 依赖注入
│   └── utils/                  # 工具函数
├── application/                # 业务逻辑层
│   ├── services/               # 服务层
│   └── usecases/               # 用例实现
├── domain/                     # 领域层
│   ├── entities/               # 领域实体
│   ├── repositories/           # 仓库接口
│   └── exceptions/             # 业务异常
├── infrastructure/             # 基础设施层
│   ├── database/               # 数据库访问
│   ├── llm/                    # 大模型调用
│   ├── streaming/              # 流式响应
│   ├── repositories/           # 仓库实现
│   └── cache/                  # 缓存实现
├── advanced_retrieval/         # 高级 RAG 检索
│   ├── query_expansion/        # 查询扩展
│   ├── retrieval/              # 多路检索
│   ├── fusion/                 # 结果融合
│   └── ranking/                # 学习排序 (LTR)
├── config/                     # 配置管理
├── scripts/                    # 维护与训练脚本
├── data/                       # 训练数据与文档
├── frontend/                   # 前端页面
│   ├── index.html              # 主页面
│   ├── js/                     # JavaScript
│   ├── css/                    # 样式表
│   └── courseware/             # 课件 PDF
└── docs/                       # 文档
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- MySQL 5.7+（可选，也可使用 SQLite）
- 腾讯云 API 密钥（在线模式需要）

### 安装

```bash
# 克隆仓库
git clone https://github.com/glr-1011/Database_System_AI_Teaching_Assistant_Project.git
cd Database_System_AI_Teaching_Assistant_Project

# 创建虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# 安装依赖
pip install -r PyCharmMiscProject/requirements_py37_fix.txt
```

### 配置

复制环境变量模板：

```bash
cp PyCharmMiscProject/.env.template PyCharmMiscProject/.env
```

编辑 `.env` 文件，填入你的配置：

```env
# 数据库配置
MYSQL_HOST=localhost
MYSQL_USER=root
MYSQL_PASSWORD=你的密码

# 腾讯云 API（在线模式必需）
TENCENT_SECRET_ID=你的SecretId
TENCENT_SECRET_KEY=你的SecretKey
```

### 启动

```bash
cd PyCharmMiscProject
python start_server.py
```

服务启动后访问 `http://localhost:8000`。

---

## API 接口

### 问答

| 方法 | 路径 | 说明 |
| ------ | ------ | ------ |
| POST | `/api/question` | 在线问答 |
| POST | `/api/question/offline` | 离线问答（仅本地知识库） |
| POST | `/api/question/stream` | 流式问答（SSE） |
| POST | `/api/optimized_question` | 优化版问答（增强检索） |

### 题目

| 方法 | 路径 | 说明 |
| ------ | ------ | ------ |
| POST | `/api/question/choice` | 选择题作答 |
| POST | `/api/question/fill-blank` | 填空题作答 |
| POST | `/api/question/sql/generate` | SQL 生成 |
| POST | `/api/question/sql/evaluate` | SQL 评估 |

### 知识图谱

| 方法 | 路径 | 说明 |
| ------ | ------ | ------ |
| GET | `/api/knowledge/graph` | 获取完整知识图谱 |
| GET | `/api/knowledge/nodes` | 获取所有知识点 |
| GET | `/api/knowledge/node/{id}` | 知识点详情 |
| GET | `/api/knowledge/search?q=` | 搜索知识点 |

### 系统

| 方法 | 路径 | 说明 |
| ------ | ------ | ------ |
| GET | `/api/health` | 健康检查 |
| GET | `/api/stats` | 系统统计 |
| GET | `/api/info` | API 信息 |

---

## 性能优化

- **缓存机制**：LRU 缓存覆盖 90%+ 热点查询
- **延迟加载**：Transformer 模型按需加载，启动内存仅 ~30MB
- **流式响应**：SSE 实时推送，首字延迟 < 2 秒
- **多路检索**：向量检索 + 关键词检索 + BM25，结果融合排序
- **LTR 精排**：基于 LightGBM 的 Learning to Rank 优化检索结果

---

## 测试

```bash
pytest PyCharmMiscProject/test/
```
