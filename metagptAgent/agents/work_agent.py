from typing import Any, Dict, Optional, List
from agents.base_agent import BaseAgent
from tools import work_tool

class WorkAgent(BaseAgent):
    """
    WorkAgent —— 智能自动化设计Agent流程图。
    优化说明：
    - 工作流自动生成流程，充分利用 intent_agent 给出的扩写/总结、check_agent 推断的agents列表。
    - 支持 main_agent 按如下方式组合参数调用，自动生产合理agent链路DAG。
    - 内部支持直接从参数(agents, agent_list, intent, check_result等)灵活自动组合，无需main_agent强行手写拼装流程。
    - 本代理核心任务是组织好流程输入，让work_tool给出结构化有向图，自动构建agent id映射。
    - 本Agent本身不做智能推断，仅负责AI流程编排和辅助诊断。
    """
    def __init__(self):
        super().__init__()
    
    def run(
        self,
        user_input: str = "",                          # 必需：为兼容main_agent统一参数风格及配合流程AI
        agent_list: Optional[List[str]] = None,        # 推荐的agent类型顺序，由check_agent返回如["knowledge", "summary"]
        intent: Any = "",                              # 扩写后的意图描述(dict/str)，一般由intent_agent输出
        check_result: Any = None,                      # check_agent输出的完整结构（含agents、intent_analysis等）
        history: Optional[Any] = None,                 # 对话历史
        agents: Optional[List[str]] = None,            # 兼容老接口
        **kwargs
    ) -> Dict[str, Any]:
        """
        智能生成工作agent流程图，融合main_agent/intent_agent/check_agent传递的多种参数，灵活自动组合。
        优先规则：
            - agent_list/check_result优先于agents参数
            - 支持intent为dict（意图总结/agent推荐）或str
        main_agent推荐调用方式示例：
            workflow_output = self.call_agent(
                "work_agent",
                user_input=user_input,
                agent_list=check_agents,             # check_agent推荐好的agent顺序
                intent=intent_summary,               # intent_agent扩写后的摘要内容
                check_result=check_result,           # check_agent回包的全部dict（如需进一步辅助决策）
                history=messages                     # 传递历史消息
            )
        """
        try:
            # ---- 1. 优先支持main_agent推荐的新式参数优先级 ----
            # agent_list 优先 > agents > 尝试自动兼容 check_result/intent
            _agent_list = None
            if agent_list is not None:
                _agent_list = agent_list
            elif agents is not None:
                _agent_list = agents
            elif check_result and isinstance(check_result, dict):
                # 根据check_agent返回结构，自动找可用agent顺序
                _agent_list = (
                    check_result.get("chosen_agents") or
                    check_result.get("agents") or
                    None
                )
                if _agent_list is None and "chosen_agent" in check_result:
                    _a = check_result.get("chosen_agent")
                    _agent_list = [_a] if _a else None
            # 兜底保护
            if not _agent_list:
                _agent_list = []

            # ---- 2. 对intent参数兼容：支持 dict/str ----
            _intent = ""
            if isinstance(intent, dict):
                _intent = (
                    intent.get("intent_summary") or
                    intent.get("summary") or
                    intent.get("expand_summary") or
                    ""
                )
            elif isinstance(intent, str):
                _intent = intent
            else:
                _intent = ""

            # ---- 3. 兼容history参数 ----
            _history = history

            # ---- 4. 调用底层work_tool：参数全部透传，兼容主流程图需求 ----
            # 允许传递所有主流程相关info（如user_input/check_result等），便于future专业节点决策agent
            workflow_graph = work_tool.get_workflow_graph(
                agent_list=_agent_list,
                intent=_intent,
                history=_history,
                check_result=check_result,
                user_input=user_input,
                **kwargs
            )

            # ---- 5. 构造 agent_id_mapping，便于main_agent路径查表 ----
            nodes = workflow_graph.get("nodes", [])  # [{"id": id, "name": agent_name}, ...]
            id_to_agent = {node["id"]: node["name"] for node in nodes}
            agent_to_ids = {}
            for node in nodes:
                agent_to_ids.setdefault(node["name"], []).append(node["id"])

            workflow_graph["agent_id_mapping"] = {
                "agent_to_ids": agent_to_ids,
                "id_to_agent": id_to_agent
            }
            return workflow_graph
        except Exception as e:
            self.logger.error(f"WorkAgent执行失败: {str(e)}")
            return {"error": str(e)}

