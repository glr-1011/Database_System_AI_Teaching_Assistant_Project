"""
强化学习多跳查询路径优化模块

使用强化学习优化知识图谱中的多跳查询路径选择。

主要功能：
1. 路径搜索空间建模
2. 基于Actor-Critic的路径选择
3. 路径质量评估
4. 在线学习和策略更新
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass, field
from collections import defaultdict, deque
import logging
import random
from enum import Enum

logger = logging.getLogger(__name__)


class PathAction(Enum):
    """路径动作"""
    EXPAND = "expand"        # 扩展路径
    PRUNE = "prune"          # 剪枝
    TERMINATE = "terminate"  # 终止
    BACKTRACK = "backtrack"  # 回溯


@dataclass
class PathState:
    """路径状态"""
    current_entity: str
    path_history: List[Tuple[str, str, str]]  # (head, relation, tail)
    query_embedding: np.ndarray
    visited_entities: Set[str] = field(default_factory=set)
    depth: int = 0
    path_score: float = 0.0


@dataclass
class PathOptimizationConfig:
    """路径优化配置"""
    # 网络配置
    state_dim: int = 256
    action_dim: int = 4
    hidden_dim: int = 128
    
    # 训练配置
    learning_rate: float = 1e-4
    gamma: float = 0.99  # 折扣因子
    tau: float = 0.005   # 软更新系数
    buffer_size: int = 10000
    batch_size: int = 64
    
    # 探索配置
    epsilon_start: float = 1.0
    epsilon_end: float = 0.1
    epsilon_decay: float = 0.995
    
    # 路径配置
    max_path_length: int = 5
    max_branches: int = 10
    min_confidence: float = 0.5
    
    # 奖励配置
    reward_correct: float = 10.0
    reward_incorrect: float = -5.0
    reward_step: float = -0.1
    reward_duplicate: float = -1.0
    
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class PathResult:
    """路径结果"""
    start_entity: str
    end_entity: str
    path: List[Tuple[str, str, str]]
    confidence: float
    relevance_score: float
    reasoning_chain: List[str]


class PathEnvironment:
    """路径搜索环境
    
    建模知识图谱上的路径搜索问题：
    - 状态：当前实体、路径历史、查询嵌入
    - 动作：扩展、剪枝、终止、回溯
    - 奖励：基于路径质量和答案相关性
    """
    
    def __init__(
        self,
        knowledge_graph: Any,
        embedding_model: Any,
        config: PathOptimizationConfig
    ):
        """初始化环境
        
        Args:
            knowledge_graph: 知识图谱
            embedding_model: 嵌入模型
            config: 配置
        """
        self.kg = knowledge_graph
        self.embedding_model = embedding_model
        self.config = config
        
        # 当前状态
        self.current_state: Optional[PathState] = None
        self.target_entities: Set[str] = set()
        self.query_text: str = ""
        
        logger.info("路径环境初始化完成")
    
    def reset(
        self,
        start_entity: str,
        query: str,
        target_entities: Optional[Set[str]] = None
    ) -> PathState:
        """重置环境
        
        Args:
            start_entity: 起始实体
            query: 查询文本
            target_entities: 目标实体集合
            
        Returns:
            初始状态
        """
        # 计算查询嵌入
        query_embedding = self._get_query_embedding(query)
        
        self.current_state = PathState(
            current_entity=start_entity,
            path_history=[],
            query_embedding=query_embedding,
            visited_entities={start_entity},
            depth=0,
            path_score=0.0
        )
        
        self.target_entities = target_entities or set()
        self.query_text = query
        
        return self.current_state
    
    def step(self, action: PathAction, next_entity: Optional[str] = None) -> Tuple[PathState, float, bool, Dict]:
        """执行动作
        
        Args:
            action: 动作
            next_entity: 下一个实体（用于EXPAND动作）
            
        Returns:
            (新状态, 奖励, 是否终止, 信息)
        """
        if self.current_state is None:
            raise RuntimeError("环境未重置")
        
        reward = self.config.reward_step
        done = False
        info = {}
        
        if action == PathAction.EXPAND and next_entity:
            # 扩展路径
            relation = self._get_relation(self.current_state.current_entity, next_entity)
            
            if relation:
                # 检查是否访问过
                if next_entity in self.current_state.visited_entities:
                    reward = self.config.reward_duplicate
                else:
                    # 更新状态
                    new_path = self.current_state.path_history + [
                        (self.current_state.current_entity, relation, next_entity)
                    ]
                    
                    # 计算路径分数
                    path_score = self._evaluate_path(new_path)
                    
                    self.current_state = PathState(
                        current_entity=next_entity,
                        path_history=new_path,
                        query_embedding=self.current_state.query_embedding,
                        visited_entities=self.current_state.visited_entities | {next_entity},
                        depth=self.current_state.depth + 1,
                        path_score=path_score
                    )
                    
                    # 检查是否到达目标
                    if next_entity in self.target_entities:
                        reward = self.config.reward_correct
                        done = True
                        info['success'] = True
            else:
                reward = self.config.reward_incorrect
        
        elif action == PathAction.PRUNE:
            # 剪枝（降低当前路径的分数）
            reward = self.config.reward_step
            info['pruned'] = True
        
        elif action == PathAction.TERMINATE:
            # 终止
            done = True
            
            # 评估最终路径
            if self.current_state.path_history:
                final_score = self._evaluate_path(self.current_state.path_history)
                if self.target_entities and self.current_state.current_entity in self.target_entities:
                    reward = self.config.reward_correct * final_score
                    info['success'] = True
                else:
                    reward = self.config.reward_incorrect * (1 - final_score)
                    info['success'] = False
        
        elif action == PathAction.BACKTRACK:
            # 回溯
            if len(self.current_state.path_history) > 0:
                # 移除最后一步
                previous_step = self.current_state.path_history[-1]
                previous_entity = previous_step[0]
                
                self.current_state = PathState(
                    current_entity=previous_entity,
                    path_history=self.current_state.path_history[:-1],
                    query_embedding=self.current_state.query_embedding,
                    visited_entities=self.current_state.visited_entities,
                    depth=self.current_state.depth - 1,
                    path_score=self.current_state.path_score * 0.9  # 回溯惩罚
                )
                reward = self.config.reward_step * 2  # 回溯成本更高
        
        # 检查最大深度
        if self.current_state.depth >= self.config.max_path_length:
            done = True
            info['max_depth_reached'] = True
        
        return self.current_state, reward, done, info
    
    def get_valid_actions(self) -> List[PathAction]:
        """获取有效动作列表
        
        Returns:
            有效动作列表
        """
        actions = [PathAction.TERMINATE]
        
        if self.current_state and self.current_state.depth > 0:
            actions.append(PathAction.BACKTRACK)
        
        # 检查是否可以扩展
        if self.current_state and self.current_state.depth < self.config.max_path_length:
            neighbors = self._get_neighbors(self.current_state.current_entity)
            if neighbors:
                actions.append(PathAction.EXPAND)
                actions.append(PathAction.PRUNE)
        
        return actions
    
    def _get_query_embedding(self, query: str) -> np.ndarray:
        """获取查询嵌入
        
        Args:
            query: 查询文本
            
        Returns:
            嵌入向量
        """
        if hasattr(self.embedding_model, 'encode'):
            return self.embedding_model.encode(query)
        return np.zeros(self.config.state_dim)
    
    def _get_neighbors(self, entity: str) -> List[str]:
        """获取邻居实体
        
        Args:
            entity: 实体ID
            
        Returns:
            邻居实体列表
        """
        # 从知识图谱获取邻居
        if hasattr(self.kg, 'get_neighbors'):
            return self.kg.get_neighbors(entity)
        return []
    
    def _get_relation(self, head: str, tail: str) -> Optional[str]:
        """获取关系
        
        Args:
            head: 头实体
            tail: 尾实体
            
        Returns:
            关系名称
        """
        if hasattr(self.kg, 'get_relation'):
            return self.kg.get_relation(head, tail)
        return None
    
    def _evaluate_path(self, path: List[Tuple[str, str, str]]) -> float:
        """评估路径质量
        
        Args:
            path: 路径
            
        Returns:
            路径分数
        """
        if not path:
            return 0.0
        
        # 基于路径长度和查询相关性的评估
        length_score = 1.0 / (1 + len(path) * 0.1)  # 较短的路径更好
        
        # 计算路径与查询的相关性
        if self.current_state:
            path_text = " ".join([f"{h} {r} {t}" for h, r, t in path])
            path_embedding = self._get_query_embedding(path_text)
            
            query_embedding = self.current_state.query_embedding
            relevance = np.dot(path_embedding, query_embedding) / (
                np.linalg.norm(path_embedding) * np.linalg.norm(query_embedding) + 1e-8
            )
        else:
            relevance = 0.5
        
        return length_score * 0.3 + relevance * 0.7


class ActorNetwork(nn.Module):
    """Actor网络 - 策略网络"""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


class CriticNetwork(nn.Module):
    """Critic网络 - 价值网络"""
    
    def __init__(self, state_dim: int, hidden_dim: int = 128):
        super().__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """添加经验"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """采样经验"""
        batch = random.sample(self.buffer, min(len(self.buffer), batch_size))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


class RLPathOptimizer:
    """强化学习路径优化器
    
    使用Actor-Critic算法优化多跳查询路径：
    1. Actor网络学习策略（选择动作）
    2. Critic网络评估价值
    3. 经验回放进行训练
    4. 软更新目标网络
    
    Attributes:
        config: 配置
        actor: Actor网络
        critic: Critic网络
        replay_buffer: 经验回放缓冲区
    """
    
    def __init__(self, config: Optional[PathOptimizationConfig] = None):
        """初始化路径优化器
        
        Args:
            config: 配置对象
        """
        self.config = config or PathOptimizationConfig()
        self.device = torch.device(self.config.device)
        
        # 网络
        self.actor = ActorNetwork(
            self.config.state_dim,
            self.config.action_dim,
            self.config.hidden_dim
        ).to(self.device)
        
        self.actor_target = ActorNetwork(
            self.config.state_dim,
            self.config.action_dim,
            self.config.hidden_dim
        ).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = CriticNetwork(
            self.config.state_dim,
            self.config.hidden_dim
        ).to(self.device)
        
        self.critic_target = CriticNetwork(
            self.config.state_dim,
            self.config.hidden_dim
        ).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # 优化器
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=self.config.learning_rate
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=self.config.learning_rate
        )
        
        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(self.config.buffer_size)
        
        # 探索参数
        self.epsilon = self.config.epsilon_start
        
        # 训练统计
        self.training_step = 0
        
        logger.info("RL路径优化器初始化完成")
    
    def select_action(
        self,
        state: PathState,
        valid_actions: List[PathAction],
        training: bool = True
    ) -> PathAction:
        """选择动作
        
        Args:
            state: 当前状态
            valid_actions: 有效动作列表
            training: 是否训练模式
            
        Returns:
            选择的动作
        """
        if training and random.random() < self.epsilon:
            # 随机探索
            return random.choice(valid_actions)
        
        # 使用Actor网络
        state_tensor = self._state_to_tensor(state)
        
        with torch.no_grad():
            action_probs = self.actor(state_tensor)
        
        # 根据有效动作过滤
        action_map = {
            PathAction.EXPAND: 0,
            PathAction.PRUNE: 1,
            PathAction.TERMINATE: 2,
            PathAction.BACKTRACK: 3
        }
        
        valid_indices = [action_map[a] for a in valid_actions]
        valid_probs = action_probs[0, valid_indices]
        
        if valid_probs.sum() > 0:
            valid_probs = valid_probs / valid_probs.sum()
            selected_idx = torch.multinomial(valid_probs, 1).item()
            return valid_actions[selected_idx]
        else:
            return random.choice(valid_actions)
    
    def train_step(self) -> Dict[str, float]:
        """执行训练步骤
        
        Returns:
            训练统计
        """
        if len(self.replay_buffer) < self.config.batch_size:
            return {}
        
        # 采样经验
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size
        )
        
        # 转换为tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 更新Critic
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            next_q = self.critic_target(next_states)
            target_q = rewards.unsqueeze(1) + self.config.gamma * next_q * (1 - dones.unsqueeze(1))
        
        current_q = self.critic(states)
        critic_loss = F.mse_loss(current_q, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 更新Actor
        action_probs = self.actor(states)
        actor_loss = -self.critic(states).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # 软更新目标网络
        self._soft_update(self.actor_target, self.actor)
        self._soft_update(self.critic_target, self.critic)
        
        # 衰减探索率
        self.epsilon = max(
            self.config.epsilon_end,
            self.epsilon * self.config.epsilon_decay
        )
        
        self.training_step += 1
        
        return {
            'critic_loss': critic_loss.item(),
            'actor_loss': actor_loss.item(),
            'epsilon': self.epsilon
        }
    
    def optimize_path(
        self,
        environment: PathEnvironment,
        start_entity: str,
        query: str,
        target_entities: Optional[Set[str]] = None,
        max_steps: int = 50
    ) -> PathResult:
        """优化查询路径
        
        Args:
            environment: 路径环境
            start_entity: 起始实体
            query: 查询
            target_entities: 目标实体
            max_steps: 最大步数
            
        Returns:
            优化后的路径结果
        """
        # 重置环境
        state = environment.reset(start_entity, query, target_entities)
        
        path_history = []
        total_reward = 0
        
        for step in range(max_steps):
            # 获取有效动作
            valid_actions = environment.get_valid_actions()
            
            # 选择动作
            action = self.select_action(state, valid_actions, training=False)
            
            # 如果是扩展动作，选择下一个实体
            next_entity = None
            if action == PathAction.EXPAND:
                neighbors = environment._get_neighbors(state.current_entity)
                if neighbors:
                    # 基于查询相关性选择邻居
                    next_entity = self._select_best_neighbor(
                        neighbors, state.query_embedding
                    )
            
            # 执行动作
            next_state, reward, done, info = environment.step(action, next_entity)
            
            total_reward += reward
            path_history.append((action, next_entity, reward))
            
            state = next_state
            
            if done:
                break
        
        # 构建结果
        return PathResult(
            start_entity=start_entity,
            end_entity=state.current_entity,
            path=state.path_history,
            confidence=state.path_score,
            relevance_score=self._calculate_relevance(state, query),
            reasoning_chain=[f"{h} -{r}-> {t}" for h, r, t in state.path_history]
        )
    
    def store_experience(
        self,
        state: PathState,
        action: PathAction,
        reward: float,
        next_state: PathState,
        done: bool
    ):
        """存储经验
        
        Args:
            state: 当前状态
            action: 动作
            reward: 奖励
            next_state: 下一状态
            done: 是否终止
        """
        state_vec = self._state_to_vector(state)
        next_state_vec = self._state_to_vector(next_state)
        action_idx = list(PathAction).index(action)
        
        self.replay_buffer.push(
            state_vec, action_idx, reward, next_state_vec, done
        )
    
    def _state_to_tensor(self, state: PathState) -> torch.Tensor:
        """状态转换为tensor
        
        Args:
            state: 状态
            
        Returns:
            状态tensor
        """
        # 简化：使用查询嵌入和路径分数
        state_vec = np.concatenate([
            state.query_embedding[:self.config.state_dim-2],
            [state.depth / self.config.max_path_length, state.path_score]
        ])
        
        return torch.FloatTensor(state_vec).unsqueeze(0).to(self.device)
    
    def _state_to_vector(self, state: PathState) -> np.ndarray:
        """状态转换为向量
        
        Args:
            state: 状态
            
        Returns:
            状态向量
        """
        return np.concatenate([
            state.query_embedding[:self.config.state_dim-2],
            [state.depth / self.config.max_path_length, state.path_score]
        ])
    
    def _select_best_neighbor(
        self,
        neighbors: List[str],
        query_embedding: np.ndarray
    ) -> str:
        """选择最佳邻居
        
        Args:
            neighbors: 邻居列表
            query_embedding: 查询嵌入
            
        Returns:
            最佳邻居
        """
        # 简化：随机选择（实际应该基于实体嵌入和查询的相关性）
        return random.choice(neighbors)
    
    def _calculate_relevance(self, state: PathState, query: str) -> float:
        """计算相关性
        
        Args:
            state: 状态
            query: 查询
            
        Returns:
            相关性分数
        """
        return state.path_score
    
    def _soft_update(self, target: nn.Module, source: nn.Module):
        """软更新网络参数
        
        Args:
            target: 目标网络
            source: 源网络
        """
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.config.tau) + param.data * self.config.tau
            )
    
    def save_model(self, path: str):
        """保存模型
        
        Args:
            path: 保存路径
        """
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step
        }, path)
        logger.info(f"模型已保存: {path}")
    
    def load_model(self, path: str):
        """加载模型
        
        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.epsilon = checkpoint.get('epsilon', self.config.epsilon_start)
        self.training_step = checkpoint.get('training_step', 0)
        
        logger.info(f"模型已加载: {path}")