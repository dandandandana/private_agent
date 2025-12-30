from typing import Optional, List
from .base_agent import BaseAgent
from tools import chat_tool  # chat_tool需要在主程序初始化后赋值为ChatTool实例
from langchain_core.messages import BaseMessage


class ChatAgent(BaseAgent):
    """
    通用对话Agent，封装ChatTool，实现对话功能
    """

    def __init__(self):
        super().__init__()
        # 注册 chat_tool 的 chat 方法
        self.register_tool("chat", lambda content, history=None, system_prompt=None: chat_tool.chat(
            content=content, history=history, system_prompt=system_prompt
        ))

    def run(
        self,
        user_input: str,
        history: Optional[List[BaseMessage]] = None,
        system_prompt: Optional[str] = None
    ) -> Optional[str]:
        """
        执行通用对话

        Args:
            user_input: 用户输入内容
            history: 对话历史消息列表
            system_prompt: 可选的system prompt, 控制回复风格或人物设定

        Returns:
            AI生成的回复文本，失败时返回None
        """
        try:
            # chat_tool 实例需在主程序里传入对应llm后赋值
            result = self.call_tool(
                tool_name="chat",
                content=user_input,
                history=history,
                system_prompt=system_prompt
            )
            return result
        except Exception as e:
            self.logger.error(f"ChatAgent执行失败: {str(e)}")
            return None

