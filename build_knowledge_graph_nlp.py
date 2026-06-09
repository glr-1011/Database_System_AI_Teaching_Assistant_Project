"""
使用NLP技术从向量数据库构建知识图谱
提取实体和关系
"""
import os
import sys
import re
import json
from collections import defaultdict
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), 'PyCharmMiscProject'))

from PyCharmMiscProject.core.database.memory_vector_store import MemoryVectorStore


class KnowledgeGraphBuilderNLP:
    """使用NLP技术构建知识图谱"""

    def __init__(self, db_path="./chroma_db", collection_name="database_course"):
        self.db_path = db_path
        self.collection_name = collection_name
        self.vector_store = None

        # 实体类型定义（数据库领域）
        self.entity_patterns = {
            "概念": [
                r'\b(Data|Database|DBMS|DBS|Data\s+type|Metadata|Entity|Attribute|Relationship|Schema|Table|View|Index|Transaction|Log|User\s+data|System\s+catalog|Data\s+dictionary)\b',
                r'\b(数据|数据库|数据类型|元数据|实体|属性|关系|模式|表|视图|索引|事务|日志|用户数据|系统目录|数据字典)\b',
                r'(?:What\s+is|A\s+)([A-Z][a-z\s]{2,20})(?:\s+is|\.|\n)',
                r'(?:称为|叫做|定义为|is\s+defined\s+as)\s*["""]?([A-Za-z一-龥\s]{2,25})["""]?'
            ],
            "操作": [
                r'\b(SELECT|INSERT|UPDATE|DELETE|CREATE|DROP|ALTER|GRANT|REVOKE|COMMIT|ROLLBACK|JOIN|WHERE|GROUP\s+BY|ORDER\s+BY|HAVING)\b',
                r'\b(查询|插入|更新|删除|创建|修改|授权|撤销|提交|回滚|连接|分组|排序)\b',
                r'\b(SQL\s+statement|SQL\s+query|SQL\s+command)\b'
            ],
            "属性": [
                r'\b([A-Za-z_]\w*(?:\s+(?:attribute|field|column|property)))\b',
                r'\b([一-龥]+(?:属性|字段|列|特性))\b',
                r'(?:id|name|sex|school|DOB|credit|grade|limit)\b'
            ],
            "约束": [
                r'\b(PRIMARY\s+KEY|FOREIGN\s+KEY|UNIQUE|NOT\s+NULL|CHECK|DEFAULT|AUTO_INCREMENT)\b',
                r'\b(主键|外键|唯一|非空|检查|默认|自增)\b',
                r'\b(constraint|restriction|rule)\b'
            ],
            "关系": [
                r'\b(one-to-one|one-to-many|many-to-many|1:1|1:N|M:N|parent-child|master-detail)\b',
                r'\b(一对一|一对多|多对多|父子|主从)\b',
                r'\b(relationship|association|connection|link)\b'
            ],
            "模型": [
                r'\b(E-R\s+model|ER\s+model|Relational\s+model|Hierarchical\s+model|Network\s+model|Object-oriented\s+model)\b',
                r'\b(E-R模型|关系模型|层次模型|网状模型|面向对象模型)\b',
                r'\b(Data\s+Model|Database\s+Model)\b'
            ]
        }

        # 关系模式定义
        self.relation_patterns = [
            # (模式名称, [实体类型1, 实体类型2], 正则表达式, 关系名称)
            ("定义关系", ["概念", None], r'([A-Za-z一-龥\s]{2,25})\s*(?:is|是|表示|定义为|指的是|means|refers\s+to)\s*([A-Za-z一-龥\s]{2,30})', "定义为"),
            ("包含关系", [None, None], r'([A-Za-z一-龥\s]{2,25})\s*(?:包含|包括|由...组成|includes|contains|comprises|consists\s+of)\s*([A-Za-z一-龥\s]{2,30})', "包含"),
            ("使用关系", [None, "操作"], r'([A-Za-z一-龥\s]{2,25})\s*(?:使用|利用|通过|采用|uses|utilizes|via|through)\s*([A-Za-z一-龥\s]{2,30}(?:语句|操作|statement|operation))', "使用"),
            ("应用于关系", ["操作", None], r'((?:SELECT|INSERT|UPDATE|DELETE)[A-Za-z\s]{0,20})\s*(?:用于|应用于|可以对|is\s+used\s+for|applies\s+to)\s*([A-Za-z一-龥\s]{2,30})', "应用于"),
            ("具有属性", [None, "属性"], r'([A-Za-z一-龥\s]{2,25})\s*(?:具有|拥有|包含|has|contains|includes)\s*([A-Za-z一-龥\s]{2,25}(?:属性|字段|attribute|field|column))', "具有属性"),
            ("约束关系", [None, "约束"], r'([A-Za-z一-龥\s]{2,25})\s*(?:受|需要|必须|subject\s+to|requires|must)\s*([A-Za-z一-龥\s]{2,20}(?:约束|限制|constraint|restriction))', "受约束于"),
            ("关联关系", [None, None], r'([A-Za-z一-龥\s]{2,25})\s*(?:与|和|with|and)\s*([A-Za-z一-龥\s]{2,25})\s*(?:相关|关联|联系|有关|related|associated|connected|linked)', "关联"),
        ]

        # 知识图谱数据
        self.entities = {}  # {entity_id: {"name": str, "type": str, "properties": {}}}
        self.relationships = []  # [{"source": id, "target": id, "type": str, "properties": {}}]
        self.entity_id_counter = 0

    def initialize_vector_store(self):
        """初始化向量存储"""
        print("初始化向量存储...")
        self.vector_store = MemoryVectorStore(
            db_path=self.db_path,
            collection_name=self.collection_name,
            auto_save=False,
            use_faiss=False
        )
        print("✅ 向量存储初始化完成")

    def extract_entities_from_text(self, text):
        """从文本中提取实体"""
        entities = []

        # 确保text是字符串
        if not isinstance(text, str):
            return entities

        for entity_type, patterns in self.entity_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE)
                for match in matches:
                    # 获取匹配的组
                    entity_name = None
                    for i in range(1, match.lastindex + 1 if match.lastindex else 1):
                        try:
                            candidate = match.group(i)
                            if candidate and len(candidate.strip()) > 1:
                                entity_name = candidate.strip()
                                break
                        except:
                            continue

                    if entity_name and len(entity_name) > 1:
                        # 清理实体名称
                        entity_name = re.sub(r'[\s"""''\'\'\'\(\)（）]+', ' ', entity_name).strip()
                        if len(entity_name) > 1 and len(entity_name) < 50:
                            entities.append({
                                "name": entity_name,
                                "type": entity_type,
                                "source_text": text[max(0, match.start()-20):min(len(text), match.end()+20)]
                            })

        return entities

    def extract_relations_from_text(self, text, extracted_entities):
        """从文本中提取关系"""
        relations = []
        entity_names = {e["name"]: e for e in extracted_entities}

        for pattern_name, entity_types, pattern, relation_type in self.relation_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                try:
                    source_candidate = match.group(1).strip() if match.lastindex >= 1 else None
                    target_candidate = match.group(2).strip() if match.lastindex >= 2 else None

                    if source_candidate and target_candidate:
                        # 查找匹配的实体
                        source_entity = None
                        target_entity = None

                        for name, entity in entity_names.items():
                            if name in source_candidate or source_candidate in name:
                                source_entity = entity
                            if name in target_candidate or target_candidate in name:
                                target_entity = entity

                        if source_entity and target_entity and source_entity != target_entity:
                            relations.append({
                                "source": source_entity["name"],
                                "target": target_entity["name"],
                                "type": relation_type,
                                "source_text": text[max(0, match.start()-30):min(len(text), match.end()+30)]
                            })
                except:
                    continue

        return relations

    def add_entity(self, name, entity_type, properties=None):
        """添加实体到知识图谱"""
        # 检查是否已存在
        for entity_id, entity in self.entities.items():
            if entity["name"] == name and entity["type"] == entity_type:
                return entity_id

        # 创建新实体
        self.entity_id_counter += 1
        entity_id = f"entity_{self.entity_id_counter}"

        self.entities[entity_id] = {
            "id": entity_id,
            "name": name,
            "type": entity_type,
            "properties": properties or {}
        }

        return entity_id

    def add_relationship(self, source_name, target_name, relation_type, properties=None):
        """添加关系到知识图谱"""
        # 查找实体ID
        source_id = None
        target_id = None

        for entity_id, entity in self.entities.items():
            if entity["name"] == source_name:
                source_id = entity_id
            if entity["name"] == target_name:
                target_id = entity_id

        if source_id and target_id:
            # 检查是否已存在相同关系
            for rel in self.relationships:
                if (rel["source"] == source_id and rel["target"] == target_id
                    and rel["type"] == relation_type):
                    return

            self.relationships.append({
                "source": source_id,
                "target": target_id,
                "type": relation_type,
                "properties": properties or {}
            })

    def build_from_vector_db(self):
        """从向量数据库构建知识图谱"""
        print("\n开始从向量数据库构建知识图谱...")

        # 获取所有文档
        documents = self.vector_store.get_all_documents()
        metadatas = self.vector_store.get_all_metadatas()

        print(f"从向量数据库加载了 {len(documents)} 个文档")

        if not documents:
            print("❌ 没有文档可供处理")
            return False

        # 处理每个文档
        for idx, (doc, metadata) in enumerate(zip(documents, metadatas)):
            if idx % 50 == 0:
                print(f"  处理文档 {idx+1}/{len(documents)}...")

            # 处理文档格式（可能是字符串或字典）
            if isinstance(doc, dict):
                text = doc.get('content', '')
            elif isinstance(doc, str):
                text = doc
            else:
                continue

            if not isinstance(text, str) or len(text) < 10:
                continue

            # 提取实体
            entities = self.extract_entities_from_text(text)

            # 添加实体
            for entity in entities:
                self.add_entity(
                    entity["name"],
                    entity["type"],
                    {"source": metadata.get("source", "unknown")}
                )

            # 提取关系
            relations = self.extract_relations_from_text(text, entities)

            # 添加关系
            for relation in relations:
                self.add_relationship(
                    relation["source"],
                    relation["target"],
                    relation["type"],
                    {"source_text": relation.get("source_text", "")[:100]}
                )

        print(f"\n✅ 知识图谱构建完成")
        print(f"  实体数量: {len(self.entities)}")
        print(f"  关系数量: {len(self.relationships)}")

        return True

    def infer_additional_relations(self):
        """推断额外的关系"""
        print("\n推断额外关系...")

        # 基于实体类型推断关系
        entities_by_type = defaultdict(list)
        for entity_id, entity in self.entities.items():
            entities_by_type[entity["type"]].append(entity)

        # 概念-操作关系
        if "概念" in entities_by_type and "操作" in entities_by_type:
            for concept in entities_by_type["概念"][:20]:  # 限制数量
                for operation in entities_by_type["操作"][:20]:
                    if concept["name"] in operation.get("properties", {}).get("source_text", ""):
                        self.add_relationship(
                            concept["name"],
                            operation["name"],
                            "相关操作",
                            {"inferred": True}
                        )

        # 操作-约束关系
        if "操作" in entities_by_type and "约束" in entities_by_type:
            for operation in entities_by_type["操作"][:20]:
                for constraint in entities_by_type["约束"][:20]:
                    self.add_relationship(
                        operation["name"],
                        constraint["name"],
                        "受约束",
                        {"inferred": True}
                    )

        print(f"  推断后关系数量: {len(self.relationships)}")

    def save_knowledge_graph(self, output_path="./chroma_db/knowledge_graph.json"):
        """保存知识图谱"""
        kg_data = {
            "entities": self.entities,
            "relationships": self.relationships,
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "entity_count": len(self.entities),
                "relationship_count": len(self.relationships),
                "source": "vector_db_nlp_extraction"
            }
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(kg_data, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 知识图谱已保存到: {output_path}")

    def save_frontend_knowledge_graph(self, output_path="./chroma_db/knowledge_graph_frontend.json"):
        """保存前端格式的知识图谱"""
        # 转换为前端格式
        nodes = []
        links = []

        # 颜色映射
        color_map = {
            "概念": "#5470c6",
            "操作": "#91cc75",
            "属性": "#fac858",
            "约束": "#ee6666",
            "关系": "#73c0de",
            "模型": "#3ba272"
        }

        for entity_id, entity in self.entities.items():
            nodes.append({
                "id": entity_id,
                "name": entity["name"],
                "category": entity["type"],
                "symbolSize": 30 + len(entity["name"]) * 2,
                "itemStyle": {"color": color_map.get(entity["type"], "#999")}
            })

        for rel in self.relationships:
            links.append({
                "source": rel["source"],
                "target": rel["target"],
                "name": rel["type"],
                "value": rel["type"]
            })

        frontend_data = {
            "nodes": nodes,
            "links": links,
            "categories": list(color_map.keys())
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(frontend_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 前端知识图谱已保存到: {output_path}")

    def run(self):
        """执行完整的知识图谱构建流程"""
        print("="*80)
        print("使用NLP技术构建知识图谱")
        print("="*80)

        # 1. 初始化
        self.initialize_vector_store()

        # 2. 从向量数据库构建
        if not self.build_from_vector_db():
            return False

        # 3. 推断额外关系
        self.infer_additional_relations()

        # 4. 保存知识图谱
        self.save_knowledge_graph()
        self.save_frontend_knowledge_graph()

        print("\n" + "="*80)
        print("知识图谱构建完成!")
        print("="*80)
        print(f"总实体数: {len(self.entities)}")
        print(f"总关系数: {len(self.relationships)}")

        return True


if __name__ == "__main__":
    builder = KnowledgeGraphBuilderNLP()
    success = builder.run()
    sys.exit(0 if success else 1)
