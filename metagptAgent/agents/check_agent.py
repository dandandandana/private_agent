from typing import Optional, List, Dict, Any

from .base_agent import BaseAgent
from tools import check_tool  # 新版：已实例化 CheckTool（详见@tools/check_tool.py）

class CheckAgent(BaseAgent):
    """
    CheckAgent 基于新版 tools/check_tool.py，结合 agents/intent_agent.py 及知识库定义，实现输入内容与对话上下文的Agent类型智能判别。
    按新版规范，summary 只作潜在总结需求标记，不实际调度 summary_agent。
    """

    def __init__(self):
        super().__init__()
        self.check_tool = check_tool            # 使用新版启发式/智能判别工具
        self.intent_agent = None                # 延迟实例化，避免LLM依赖环
        self.register_tool("check", self.check_tool.check)
        self.register_tool("choose_agents", self.check_tool.choose_agents)

    def _get_intent_agent(self, llm=None):
        # 延迟加载IntentAgent（防止LLM未初始化时导入出错）
        if self.intent_agent is None:
            from agents.intent_agent import IntentAgent
            self.intent_agent = IntentAgent(llm=llm) if llm is not None else IntentAgent()
        return self.intent_agent

    def run(
        self,
        user_input: str = "",
        intent: Optional[Any] = None,
        history: Optional[list] = None,
        prev_output: Optional[Any] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        新版入口：综合根据输入、上下文（history）、可选显式intent，输出推荐agent、结构化意图、详细命中布尔表。
        Args:
            user_input: 用户输入
            intent: 可选intent分析结果（dict/str）
            history: 对话历史
            prev_output: 兼容主流程，不用
            kwargs: 允许传入llm等
        Returns:
            dict {
                "agents": [...],              # 推荐的有序agent类型列表
                "agent_check_dict": {...},    # agent类型命中布尔表
                "intent_analysis": {...},     # 结构化意图分析 dict/str（见intent_agent）
            }
        """
        try:
            # 1. 获取结构化意图
            intent_info, intent_summary = None, None

            if intent is not None:
                intent_info = intent
                if isinstance(intent, dict):
                    intent_summary = intent.get("expand_summary") or intent.get("summary")
                elif isinstance(intent, str):
                    intent_summary = intent
            else:
                llm = kwargs.get("llm")
                intent_info = self._get_intent_agent(llm=llm).run(
                    user_input=user_input, history=history
                )
                if isinstance(intent_info, dict):
                    intent_summary = intent_info.get("expand_summary") or intent_info.get("summary")
                elif isinstance(intent_info, str):
                    intent_summary = intent_info

            # 2. 用新版check_tool判别/排序
            check_result = self.call_tool(
                "check",
                user_input=user_input,
                history=history,
                intent_summary=intent_summary,
            )
            agents = self.call_tool(
                "choose_agents",
                user_input=user_input,
                history=history,
                intent_summary=intent_summary,
            )

            # 3. summary 仅作标记，实际调度留主流程，其它兼容性保障
            result = {
                "agents": agents,
                "agent_check_dict": check_result,
                "intent_analysis": intent_info,
            }
            return result
        except Exception as e:
            self.logger.error(f"CheckAgent执行失败: {str(e)}")
            return {"error": str(e)}
