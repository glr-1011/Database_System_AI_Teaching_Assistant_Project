from fastapi import APIRouter, HTTPException
from typing import Dict, List, Any, Optional
from functools import lru_cache
import os
import json

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


def load_knowledge_graph_from_file() -> Dict[str, Any]:
    """从文件加载知识图谱并转换为前端需要的格式"""
    # 获取项目根目录
    current_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    kg_path = os.path.join(current_dir, "chroma_db", "knowledge_graph.json")

    # 默认数据（硬编码备份）
    default_data = {
        "nodes": [
            {"id": "1", "name": "数据库基础", "category": 0, "symbolSize": 40},
            {"id": "2", "name": "关系模型", "category": 0, "symbolSize": 35},
            {"id": "3", "name": "SQL语言", "category": 0, "symbolSize": 35},
            {"id": "4", "name": "数据库设计", "category": 0, "symbolSize": 35},
            {"id": "5", "name": "数据库规范化", "category": 1, "symbolSize": 30},
            {"id": "6", "name": "1NF", "category": 2, "symbolSize": 25},
            {"id": "7", "name": "2NF", "category": 2, "symbolSize": 25},
            {"id": "8", "name": "3NF", "category": 2, "symbolSize": 25},
            {"id": "9", "name": "BCNF", "category": 2, "symbolSize": 25},
            {"id": "10", "name": "ER模型", "category": 1, "symbolSize": 30},
            {"id": "11", "name": "实体", "category": 2, "symbolSize": 25},
            {"id": "12", "name": "属性", "category": 2, "symbolSize": 25},
            {"id": "13", "name": "关系", "category": 2, "symbolSize": 25},
            {"id": "14", "name": "SQL查询", "category": 1, "symbolSize": 30},
            {"id": "15", "name": "SELECT语句", "category": 2, "symbolSize": 25},
            {"id": "16", "name": "JOIN操作", "category": 2, "symbolSize": 25},
            {"id": "17", "name": "聚合函数", "category": 2, "symbolSize": 25},
            {"id": "18", "name": "数据库事务", "category": 0, "symbolSize": 35},
            {"id": "19", "name": "ACID特性", "category": 1, "symbolSize": 30},
            {"id": "20", "name": "并发控制", "category": 1, "symbolSize": 30},
            {"id": "21", "name": "锁机制", "category": 2, "symbolSize": 25},
            {"id": "22", "name": "隔离级别", "category": 2, "symbolSize": 25},
            {"id": "23", "name": "数据库索引", "category": 0, "symbolSize": 35},
            {"id": "24", "name": "B树索引", "category": 1, "symbolSize": 30},
            {"id": "25", "name": "哈希索引", "category": 1, "symbolSize": 30},
            {"id": "26", "name": "全文索引", "category": 1, "symbolSize": 30}
        ],
        "links": [
            {"source": "1", "target": "2", "name": "包含"},
            {"source": "1", "target": "3", "name": "包含"},
            {"source": "1", "target": "4", "name": "包含"},
            {"source": "4", "target": "5", "name": "包含"},
            {"source": "5", "target": "6", "name": "包含"},
            {"source": "5", "target": "7", "name": "包含"},
            {"source": "5", "target": "8", "name": "包含"},
            {"source": "5", "target": "9", "name": "包含"},
            {"source": "4", "target": "10", "name": "包含"},
            {"source": "10", "target": "11", "name": "包含"},
            {"source": "10", "target": "12", "name": "包含"},
            {"source": "10", "target": "13", "name": "包含"},
            {"source": "3", "target": "14", "name": "包含"},
            {"source": "14", "target": "15", "name": "包含"},
            {"source": "14", "target": "16", "name": "包含"},
            {"source": "14", "target": "17", "name": "包含"},
            {"source": "1", "target": "18", "name": "包含"},
            {"source": "18", "target": "19", "name": "包含"},
            {"source": "18", "target": "20", "name": "包含"},
            {"source": "20", "target": "21", "name": "包含"},
            {"source": "20", "target": "22", "name": "包含"},
            {"source": "1", "target": "23", "name": "包含"},
            {"source": "23", "target": "24", "name": "包含"},
            {"source": "23", "target": "25", "name": "包含"},
            {"source": "23", "target": "26", "name": "包含"}
        ],
        "categories": [
            {"name": "一级知识点"},
            {"name": "二级知识点"},
            {"name": "三级知识点"}
        ]
    }

    # 尝试从文件加载
    if not os.path.exists(kg_path):
        print(f"知识图谱文件不存在: {kg_path}，使用默认数据")
        return default_data

    try:
        with open(kg_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)

        # 转换为前端需要的格式
        nodes = []
        links = []

        for node_id, node_data in raw_data.items():
            metadata = node_data.get("metadata", {})
            category = metadata.get("category", 0)

            # 根据category计算symbolSize
            symbol_size = 40 if category == 0 else 30 if category == 1 else 25

            nodes.append({
                "id": node_id,
                "name": metadata.get("name", f"知识点{node_id}"),
                "category": category,
                "symbolSize": symbol_size
            })

            # 处理关系
            relations = node_data.get("relations", [])
            for rel in relations:
                links.append({
                    "source": node_id,
                    "target": rel.get("target", ""),
                    "name": rel.get("type", "关联")
                })

        # 如果没有从文件加载到数据，使用默认数据
        if not nodes:
            print("知识图谱文件为空，使用默认数据")
            return default_data

        return {
            "nodes": nodes,
            "links": links,
            "categories": [
                {"name": "一级知识点"},
                {"name": "二级知识点"},
                {"name": "三级知识点"}
            ]
        }

    except Exception as e:
        print(f"加载知识图谱文件失败: {e}，使用默认数据")
        return default_data


# 加载知识图谱数据
knowledge_graph_data = load_knowledge_graph_from_file()

# 知识图谱数据（保留原有硬编码数据作为备份）
_knowledge_graph_data_backup = {
    "nodes": [
        {"id": "1", "name": "数据库基础", "category": 0, "symbolSize": 40},
        {"id": "2", "name": "关系模型", "category": 0, "symbolSize": 35},
        {"id": "3", "name": "SQL语言", "category": 0, "symbolSize": 35},
        {"id": "4", "name": "数据库设计", "category": 0, "symbolSize": 35},
        {"id": "5", "name": "数据库规范化", "category": 1, "symbolSize": 30},
        {"id": "6", "name": "1NF", "category": 2, "symbolSize": 25},
        {"id": "7", "name": "2NF", "category": 2, "symbolSize": 25},
        {"id": "8", "name": "3NF", "category": 2, "symbolSize": 25},
        {"id": "9", "name": "BCNF", "category": 2, "symbolSize": 25},
        {"id": "10", "name": "ER模型", "category": 1, "symbolSize": 30},
        {"id": "11", "name": "实体", "category": 2, "symbolSize": 25},
        {"id": "12", "name": "属性", "category": 2, "symbolSize": 25},
        {"id": "13", "name": "关系", "category": 2, "symbolSize": 25},
        {"id": "14", "name": "SQL查询", "category": 1, "symbolSize": 30},
        {"id": "15", "name": "SELECT语句", "category": 2, "symbolSize": 25},
        {"id": "16", "name": "JOIN操作", "category": 2, "symbolSize": 25},
        {"id": "17", "name": "聚合函数", "category": 2, "symbolSize": 25},
        {"id": "18", "name": "数据库事务", "category": 0, "symbolSize": 35},
        {"id": "19", "name": "ACID特性", "category": 1, "symbolSize": 30},
        {"id": "20", "name": "并发控制", "category": 1, "symbolSize": 30},
        {"id": "21", "name": "锁机制", "category": 2, "symbolSize": 25},
        {"id": "22", "name": "隔离级别", "category": 2, "symbolSize": 25},
        {"id": "23", "name": "数据库索引", "category": 0, "symbolSize": 35},
        {"id": "24", "name": "B树索引", "category": 1, "symbolSize": 30},
        {"id": "25", "name": "哈希索引", "category": 1, "symbolSize": 30},
        {"id": "26", "name": "全文索引", "category": 1, "symbolSize": 30}
    ],
    "links": [
        {"source": "1", "target": "2", "name": "包含"},
        {"source": "1", "target": "3", "name": "包含"},
        {"source": "1", "target": "4", "name": "包含"},
        {"source": "4", "target": "5", "name": "包含"},
        {"source": "5", "target": "6", "name": "包含"},
        {"source": "5", "target": "7", "name": "包含"},
        {"source": "5", "target": "8", "name": "包含"},
        {"source": "5", "target": "9", "name": "包含"},
        {"source": "4", "target": "10", "name": "包含"},
        {"source": "10", "target": "11", "name": "包含"},
        {"source": "10", "target": "12", "name": "包含"},
        {"source": "10", "target": "13", "name": "包含"},
        {"source": "3", "target": "14", "name": "包含"},
        {"source": "14", "target": "15", "name": "包含"},
        {"source": "14", "target": "16", "name": "包含"},
        {"source": "14", "target": "17", "name": "包含"},
        {"source": "1", "target": "18", "name": "包含"},
        {"source": "18", "target": "19", "name": "包含"},
        {"source": "18", "target": "20", "name": "包含"},
        {"source": "20", "target": "21", "name": "包含"},
        {"source": "20", "target": "22", "name": "包含"},
        {"source": "1", "target": "23", "name": "包含"},
        {"source": "23", "target": "24", "name": "包含"},
        {"source": "23", "target": "25", "name": "包含"},
        {"source": "23", "target": "26", "name": "包含"}
    ],
    "categories": [
        {"name": "一级知识点"},
        {"name": "二级知识点"},
        {"name": "三级知识点"}
    ]
}

# 节点详情信息
node_details = {
    "1": {
        "name": "数据库基础",
        "description": "数据库是按照一定的数据结构组织、存储和管理数据的仓库。数据库基础包括数据库的基本概念、分类、特点等内容。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 1,
        "relations": [
            {"target": "关系模型", "type": "包含"},
            {"target": "SQL语言", "type": "包含"},
            {"target": "数据库设计", "type": "包含"},
            {"target": "数据库事务", "type": "包含"},
            {"target": "数据库索引", "type": "包含"}
        ]
    },
    "2": {
        "name": "关系模型",
        "description": "关系模型是数据库系统中最常用的数据模型，它用二维表结构来表示实体和实体之间的联系。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 2,
        "relations": [
            {"target": "数据库基础", "type": "属于"}
        ]
    },
    "3": {
        "name": "SQL语言",
        "description": "SQL（Structured Query Language）是结构化查询语言，用于管理关系数据库系统。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "数据库基础", "type": "属于"},
            {"target": "SQL查询", "type": "包含"}
        ]
    },
    "4": {
        "name": "数据库设计",
        "description": "数据库设计是指根据业务需求，设计数据库的结构和关系，包括概念设计、逻辑设计和物理设计。",
        "courseware": "Chapter+4+(Relational+Theory).pdf",
        "chapter": 4,
        "relations": [
            {"target": "数据库基础", "type": "属于"},
            {"target": "数据库规范化", "type": "包含"},
            {"target": "ER模型", "type": "包含"}
        ]
    },
    "5": {
        "name": "数据库规范化",
        "description": "数据库规范化是将表分解为更小、更规范的结构的过程，目的是减少数据冗余和避免数据异常。",
        "courseware": "Chapter+5(DB+Design).pdf",
        "chapter": 5,
        "relations": [
            {"target": "数据库设计", "type": "属于"},
            {"target": "1NF", "type": "包含"},
            {"target": "2NF", "type": "包含"},
            {"target": "3NF", "type": "包含"},
            {"target": "BCNF", "type": "包含"}
        ]
    },
    "6": {
        "name": "1NF",
        "description": "第一范式要求表中的每个字段都是不可再分的原子值。",
        "courseware": "Chapter+5(DB+Design).pdf",
        "chapter": 5,
        "relations": [
            {"target": "数据库规范化", "type": "属于"}
        ]
    },
    "7": {
        "name": "2NF",
        "description": "第二范式要求：1. 满足1NF；2. 非主属性完全依赖于候选键。",
        "courseware": "Chapter+5(DB+Design).pdf",
        "chapter": 5,
        "relations": [
            {"target": "数据库规范化", "type": "属于"}
        ]
    },
    "8": {
        "name": "3NF",
        "description": "第三范式要求表中的非主键列不传递依赖于主键。",
        "courseware": "Chapter+5(DB+Design).pdf",
        "chapter": 5,
        "relations": [
            {"target": "数据库规范化", "type": "属于"}
        ]
    },
    "9": {
        "name": "BCNF",
        "description": "BC范式要求表中的所有决定因素都是候选键。",
        "courseware": "Chapter+5(DB+Design).pdf",
        "chapter": 5,
        "relations": [
            {"target": "数据库规范化", "type": "属于"}
        ]
    },
    "10": {
        "name": "ER模型",
        "description": "ER模型（实体-关系模型）是一种用于数据库设计的概念模型，用于表示实体、属性和关系。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 2,
        "relations": [
            {"target": "数据库设计", "type": "属于"},
            {"target": "实体", "type": "包含"},
            {"target": "属性", "type": "包含"},
            {"target": "关系", "type": "包含"}
        ]
    },
    "11": {
        "name": "实体",
        "description": "实体是现实世界中具有独立存在意义的事物，如学生、课程等。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 2,
        "relations": [
            {"target": "ER模型", "type": "属于"}
        ]
    },
    "12": {
        "name": "属性",
        "description": "属性是实体的特征或性质，如学生的学号、姓名等。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 2,
        "relations": [
            {"target": "ER模型", "type": "属于"}
        ]
    },
    "13": {
        "name": "关系",
        "description": "关系是实体之间的联系，如学生与课程之间的选课关系。",
        "courseware": "Chapter+1+2+(Introduction+and+ER+model).pdf",
        "chapter": 2,
        "relations": [
            {"target": "ER模型", "type": "属于"}
        ]
    },
    "14": {
        "name": "SQL查询",
        "description": "SQL查询是使用SQL语言从数据库中检索数据的操作。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "SQL语言", "type": "属于"},
            {"target": "SELECT语句", "type": "包含"},
            {"target": "JOIN操作", "type": "包含"},
            {"target": "聚合函数", "type": "包含"}
        ]
    },
    "15": {
        "name": "SELECT语句",
        "description": "SELECT语句是SQL中用于查询数据的基本语句。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "SQL查询", "type": "属于"}
        ]
    },
    "16": {
        "name": "JOIN操作",
        "description": "JOIN操作用于根据两个或多个表中的列之间的关系，从这些表中查询数据。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "SQL查询", "type": "属于"}
        ]
    },
    "17": {
        "name": "聚合函数",
        "description": "聚合函数用于对一组值执行计算并返回单个值，如SUM、AVG、COUNT等。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "SQL查询", "type": "属于"}
        ]
    },
    "18": {
        "name": "数据库事务",
        "description": "事务是数据库操作的一个逻辑单元，要么全部执行成功，要么全部回滚。",
        "courseware": "Chapter+6-8(DB安全性,并发，恢复).pdf",
        "chapter": 6,
        "relations": [
            {"target": "数据库基础", "type": "属于"},
            {"target": "ACID特性", "type": "包含"},
            {"target": "并发控制", "type": "包含"}
        ]
    },
    "19": {
        "name": "ACID特性",
        "description": "ACID特性包括原子性（Atomicity）、一致性（Consistency）、隔离性（Isolation）和持久性（Durability）。",
        "courseware": "Chapter+6-8(DB安全性,并发，恢复).pdf",
        "chapter": 6,
        "relations": [
            {"target": "数据库事务", "type": "属于"}
        ]
    },
    "20": {
        "name": "并发控制",
        "description": "并发控制是指多个事务同时执行时，确保数据一致性的机制。",
        "courseware": "Chapter+6-8(DB安全性,并发，恢复).pdf",
        "chapter": 6,
        "relations": [
            {"target": "数据库事务", "type": "属于"},
            {"target": "锁机制", "type": "包含"},
            {"target": "隔离级别", "type": "包含"}
        ]
    },
    "21": {
        "name": "锁机制",
        "description": "锁机制是并发控制的重要手段，通过对数据加锁来防止并发操作导致的数据不一致。",
        "courseware": "Chapter+6-8(DB安全性,并发，恢复).pdf",
        "chapter": 6,
        "relations": [
            {"target": "并发控制", "type": "属于"}
        ]
    },
    "22": {
        "name": "隔离级别",
        "description": "隔离级别定义了事务之间的隔离程度，包括读未提交、读已提交、可重复读和串行化。",
        "courseware": "Chapter+6-8(DB安全性,并发，恢复).pdf",
        "chapter": 6,
        "relations": [
            {"target": "并发控制", "type": "属于"}
        ]
    },
    "23": {
        "name": "数据库索引",
        "description": "数据库索引是一种数据结构，用于快速查询数据库表中的数据。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "数据库基础", "type": "属于"},
            {"target": "B树索引", "type": "包含"},
            {"target": "哈希索引", "type": "包含"},
            {"target": "全文索引", "type": "包含"}
        ]
    },
    "24": {
        "name": "B树索引",
        "description": "B树索引是一种平衡树结构，适用于范围查询和排序操作。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "数据库索引", "type": "属于"}
        ]
    },
    "25": {
        "name": "哈希索引",
        "description": "哈希索引使用哈希函数将键映射到存储位置，适用于等值查询。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "数据库索引", "type": "属于"}
        ]
    },
    "26": {
        "name": "全文索引",
        "description": "全文索引用于全文搜索，支持对文本内容的关键词搜索。",
        "courseware": "Chapter+3-1+(SQL-DDL).pdf",
        "chapter": 3,
        "relations": [
            {"target": "数据库索引", "type": "属于"}
        ]
    }
}


@router.get("/graph")
@lru_cache(maxsize=1)
def get_knowledge_graph() -> Dict[str, Any]:
    """获取完整的知识图谱数据"""
    return knowledge_graph_data


@router.get("/nodes")
@lru_cache(maxsize=1)
def get_all_nodes() -> List[Dict[str, Any]]:
    """获取所有知识点节点"""
    return knowledge_graph_data.get("nodes", [])


@router.get("/nodes/level/{level}")
@lru_cache(maxsize=10)
def get_nodes_by_level(level: int) -> List[Dict[str, Any]]:
    """根据级别获取知识点节点"""
    nodes = knowledge_graph_data.get("nodes", [])
    return [node for node in nodes if node.get("category") == level]


@router.get("/node/{node_id}")
@lru_cache(maxsize=30)
def get_node_details(node_id: str) -> Dict[str, Any]:
    """获取知识点详情"""
    if node_id not in node_details:
        raise HTTPException(status_code=404, detail="知识点不存在")
    return node_details[node_id]


@router.get("/node/{node_id}/children")
@lru_cache(maxsize=30)
def get_node_children(node_id: str) -> List[Dict[str, Any]]:
    """获取知识点的子节点"""
    links = knowledge_graph_data.get("links", [])
    child_node_ids = [link["target"] for link in links if link["source"] == node_id]
    
    nodes = knowledge_graph_data.get("nodes", [])
    return [node for node in nodes if node["id"] in child_node_ids]


@router.get("/search")
@lru_cache(maxsize=100)
def search_nodes(query: Optional[str] = None) -> List[Dict[str, Any]]:
    """搜索知识点"""
    nodes = knowledge_graph_data.get("nodes", [])
    if not query:
        return nodes
    query_lower = query.lower()
    return [node for node in nodes if query_lower in node["name"].lower()]


@router.get("/categories")
@lru_cache(maxsize=1)
def get_categories() -> List[Dict[str, Any]]:
    """获取知识点分类"""
    return knowledge_graph_data.get("categories", [])