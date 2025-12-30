from typing import Optional, List, Union
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_community.chat_models import ChatTongyi

from config import config
from .base_agent import BaseAgent
from tools.summary_tool import SummaryTool  # 导入总结工具类


class SummaryAgent(BaseAgent):
    """总结代理，专注于调用SummaryTool处理文本和对话总结"""

    def __init__(self, llm: ChatTongyi):
        super().__init__()
        # 初始化总结工具（依赖传入的LLM实例）
        self.summary_tool = SummaryTool(llm)
        # 注册SummaryTool中的核心方法，与工具类方法一一对应
        self.register_tool("summarize_texts", self.summary_tool.summarize_texts)
        self.register_tool("summarize_conversation", self.summary_tool.summarize_conversation)
        self.llm = llm  # 保留LLM实例供扩展使用

    def run(
            self,
            content: Union[List[str], List[BaseMessage]],
            is_conversation: bool = False,
            length: str = "简洁"
    ) -> Optional[str]:
        """
        统一入口：根据内容类型选择对应的总结方法

        Args:
            content: 待总结内容（文本列表或对话消息列表）
            is_conversation: 是否为对话总结（区分内容类型）
            length: 总结粒度（"简洁"或"详细"）

        Returns:
            总结结果字符串，失败时返回None
        """
        try:
            # 校验输入长度（可选：根据配置限制最大处理量）
            if len(content) > config.SUMMARY_MAX_TEXTS:
                self.logger.warning(
                    f"输入内容超过最大限制({config.SUMMARY_MAX_TEXTS})，将截断处理"
                )
                content = content[:config.SUMMARY_MAX_TEXTS]

            # 根据内容类型调用对应的工具方法
            if is_conversation:
                # 确保输入是对话消息列表
                if not all(isinstance(item, BaseMessage) for item in content):
                    raise ValueError("对话总结要求输入BaseMessage列表")
                return self.call_tool(
                    tool_name="summarize_conversation",
                    messages=content,
                    length=length
                )
            else:
                # 确保输入是文本字符串列表
                if not all(isinstance(item, str) for item in content):
                    raise ValueError("文本总结要求输入字符串列表")
                return self.call_tool(
                    tool_name="summarize_texts",
                    texts=content,
                    length=length
                )
        except Exception as e:
            self.logger.error(f"SummaryAgent执行失败: {str(e)}")
            return None