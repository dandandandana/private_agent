# metagptAgent/agents/intent_agent.py
from typing import Optional, List, Dict, Any
from .base_agent import BaseAgent
from tools.intent_tool import IntentAnalysisTool
from langchain_core.messages import BaseMessage
from config import config

class IntentAgent(BaseAgent):
    """
    意图分析Agent，结合大模型与知识库完成用户意图扩写与解析
    - 输出结构化意图结果，便于被其他Agent精准调用
    - 支持对简短需求的智能扩写，为后续Agent分派提供判断依据
    """

    def __init__(self, llm=None):
        super().__init__()
        # @tools/intent_tool.py 不要延时初始化这个agent
        self._llm = llm if llm is not None else getattr(config, "LLM_INSTANCE", None)
        if self._llm is None:
            raise ValueError("IntentAgent: 必须传入有效的 LLM 实例（参数 llm 或 config.LLM_INSTANCE）")
        self.intent_tool = IntentAnalysisTool(self._llm)
        self.register_tool("expand_intent", self.intent_tool.expand_intent)
        self.register_tool("analyze_intent", self.intent_tool.analyze_intent)

    def run(
        self,
        user_input: str,
        history: List[BaseMessage] = None
    ) -> Optional[Dict[str, Any]]:
        """
        智能分析用户输入的意图，并返回结构化结果

        Args:
            user_input: 用户输入内容
            history: 对话历史消息列表

        Returns:
            dict: {
                "intent_summary": 扩写后的意图简明描述(str),
                "raw_input": 用户原始输入(str),
                "agent_suggestion": 推断建议调用的Agent类型(list of str)
            }
            失败时返回None
        """
        try:
            # 1. 调用意图扩写
            summary = self.call_tool(
                tool_name="expand_intent",
                user_input=user_input,
                history=history
            )
            if not summary:
                self.logger.warning(f"IntentAgent: 意图扩写失败: {user_input}")
                return None

            # 2. 根据扩写结果推断建议Agent类型
            agent_types = self.suggest_agents(summary)

            result = {
                "intent_summary": summary,
                "raw_input": user_input,
                "agent_suggestion": agent_types
            }
            self.logger.debug(f"IntentAgent结构化输出: {result}")
            return result
        except Exception as e:
            self.logger.error(f"IntentAgent执行失败: {str(e)}")
            return None

    def suggest_agents(self, expand_summary: str) -> List[str]:
        """
        调用内置逻辑，根据扩写结果判断应激活的Agent类型（与CheckTool/_agent_from_intent一致）
        """
        # 这里可进一步解耦，如果要多处统一，同步check_tool.py里的逻辑
        agent_priority = ["view_web", "intent", "knowledge", "rag", "merge_search", "summary"]
        res = []
        s = expand_summary.strip() if expand_summary else ""
        if not s:
            return []
        s_lower = s.lower()

        import re
        web_pattern = re.compile(r'(https?://|www\.)')
        if web_pattern.search(s):
            res.append("view_web")
        if any(word in s for word in ["本地知识库", "本地知识", "本地文档", "知识库", "资料库", "项目文档"]):
            res.append("knowledge")
        if any(word in s_lower for word in ["rag", "向量", "语义检索", "相似文档", "嵌入检索"]):
            res.append("rag")
        if any(word in s for word in ["总结", "梳理", "概括", "归纳", "精炼"]):
            res.append("summary")
        if any(word in s for word in ["联网", "搜索", "查询", "查找", "检索", "实时", "网页", "外部信息"]):
            res.append("merge_search")
        # 明确意图/需求分析
        if ("意图" in s or "需求" in s or "目的" in s) and ("分析" in s or "希望AI" in s):
            res.append("intent")
        out = []
        seen = set()
        for ag in agent_priority:
            if ag in res and ag not in seen:
                out.append(ag)
                seen.add(ag)
        return out