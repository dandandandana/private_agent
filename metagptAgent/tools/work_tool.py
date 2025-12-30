"""
work_tool.py

本模块结合 entity/graph.py、agents/check_agent.py、agents/intent_agent.py
实现：基于外部给出的agent建议及意图分析（本工具只接受和处理，不主动调用agent、不会重复消耗agent资源），结合graph形成有向工作流图，实现可控的agent决策有向链和完整的工作流管理。
本增强: 给每个节点分配编号，输出节点编号与名称映射，同时生成有向邻接矩阵表示有向图结构，方便后续agent查询与调用。
"""

from typing import List, Dict, Any, Optional, Union

from entity.graph import AgentWorkflowGraph

import numpy as np  # 用于生成邻接矩阵

class WorkTool:
    """
    根据外部提供的agent序列及意图描述、结合AgentWorkflowGraph的决策规则，
    生成反映用户意图的有向agent工作流（可用于可视化、审计或灵活的自动控制）。
    支持为每个节点分配编号，输出邻接矩阵辅助agent调用。
    本类不主动调用agent，只处理传入的数据，避免无谓消耗agent资源。
    """

    def __init__(self):
        self.workflow_graph = AgentWorkflowGraph()

    def get_workflow_graph(
        self,
        agents: Union[List[str], None] = None,
        intent: str = "",
        history: Any = None,
        agent_list: Union[List[str], None] = None,     # 兼容main_agent/work_agent新参数风格
        check_result: Any = None,                      # 保留，便于未来扩展
        user_input: str = "",                          # 兼容main_agent调用
        **kwargs                                        # 其他参数兜底
    ) -> Dict[str, Any]:
        """
        生成agent有向流图（不主动调用AI/agent）。外部需先调用check_agent/intent_agent等并传入必要信息。
        支持main_agent/work_agent等风格参数调用：

            - 兼容 agents=... 或 agent_list=...
            - 兼容 intent=..., user_input=..., history=..., check_result=...

        返回结构包含所有关键信息，并提供节点编号映射。
        """

        # 优先兼容main_agent/work_agent的参数调用方式
        _agents = None
        # 优先使用agent_list
        if agent_list is not None:
            _agents = agent_list
        elif agents is not None:
            _agents = agents
        else:
            _agents = []

        # 为了适配main_agent传递的意图（intent参数已兼容）
        _intent = intent or ""
        # history、user_input可直接透传给后续可选功能

        # start_node 视为工作流的始点
        start_agent_name = self.workflow_graph.start_node

        # 构造实际涉及到的节点列表（含start节点）
        if not _agents:
            involved_agents = [start_agent_name]
        else:
            involved_agents = [start_agent_name] + _agents

        # 分配编号: 保证顺序唯一
        node_id_map = {name: idx for idx, name in enumerate(involved_agents)}
        id_node_map = {idx: name for name, idx in node_id_map.items()}

        # 生成编号+名称映射的节点信息
        nodes = [{"id": idx, "name": name} for idx, name in id_node_map.items()]

        # 构建实际有效的边(编号表示)
        edges = []
        current = start_agent_name
        traversed = set()
        nodes_in_path = []

        for agent in _agents:
            # graph判定能否从current到agent，合法则添加边，否则寻找可互通路径（只做直接合法可达）
            if self.workflow_graph.is_valid_transition(current, agent):
                if agent not in nodes_in_path:
                    nodes_in_path.append(agent)
                edges.append([node_id_map[current], node_id_map[agent]])
                traversed.add(agent)
                current = agent
            elif agent == start_agent_name:
                continue    # 避免自身回环
            else:
                # 若不能直连，但为链路起点，则允许直接进入
                if not nodes_in_path:
                    nodes_in_path.append(agent)
                    edges.append([node_id_map[current], node_id_map[agent]])
                    traversed.add(agent)
                    current = agent
                else:
                    continue  # 跳过无法合法衔接的agent

        # 补上agents中的遗漏节点作为独立点
        for agent in _agents:
            if agent not in traversed and agent not in nodes_in_path:
                nodes_in_path.append(agent)

        # 终点判定: 工作流最后一个节点(已被编号)
        if nodes_in_path:
            end_agent_name = current
        else:
            end_agent_name = start_agent_name

        start_agent_id = node_id_map[start_agent_name]
        end_agent_id = node_id_map[end_agent_name]

        # 构建邻接矩阵: 二维0/1数组，adj[i][j] = 1表示有向边 i->j
        n = len(nodes)
        adjacency_matrix = np.zeros((n, n), dtype=int)
        for edge in edges:
            i, j = edge
            adjacency_matrix[i][j] = 1
        adjacency_matrix_list = adjacency_matrix.tolist()

        # 兼容新版main_agent/work_agent的agent_id_mapping字典
        # id -> agent_name
        id_to_agent = {node["id"]: node["name"] for node in nodes}
        # agent_name -> [id, ...]
        agent_to_ids = {}
        for node in nodes:
            agent_to_ids.setdefault(node["name"], []).append(node["id"])

        ret = {
            "intent": _intent or "",
            "nodes": nodes,
            "node_id_map": node_id_map,  # 可用于名称到编号查询
            "edges": [{"from": edge[0], "to": edge[1]} for edge in edges],  # main_agent期望dict型边
            "adjacency_matrix": adjacency_matrix_list,
            "start": start_agent_id,
            "end": end_agent_id,
            "agent_id_mapping": {
                "agent_to_ids": agent_to_ids,
                "id_to_agent": id_to_agent
            }
        }
        return ret

    def get_workflow(
        self,
        agents: Union[List[str], None] = None,
        intent: str = "",
        history: Any = None,
        agent_list: Union[List[str], None] = None,
        **kwargs
    ) -> List[str]:
        """
        返回agent顺序工作流链（兼容旧接口，仅返回序列名称，不含编号）
        兼容 agents=... 或 agent_list=...
        注意: agents需由外部Agent/Tool判定决策产生后传入
        """
        # 兼容参数
        _agents = agent_list if agent_list is not None else agents if agents is not None else []
        workflow_graph_info = self.get_workflow_graph(_agents, intent, history)
        # 用编号映射还原节点顺序, 排除起始节点
        nodes = workflow_graph_info.get("nodes", [])
        start_id = workflow_graph_info.get("start")
        seq = [node["name"] for node in nodes if node["id"] != start_id]
        return seq

# 工具单例
work_tool = WorkTool()
