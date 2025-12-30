from typing import List, Optional, Union
from langchain_core.messages import BaseMessage
from langchain_community.chat_models import ChatTongyi

class ChatTool:
    """
    通用聊天工具Agent。可接受文本或对话消息，调用大模型产生聊天回复。
    注意：务必确保初始化ChatTool实例，并赋值给tools.chat_tool!
    """

    def __init__(self, llm: ChatTongyi):
        self.llm = llm

    def chat(
        self,
        content: Union[str, List[BaseMessage]],
        history: Optional[List[BaseMessage]] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        聊天回复主入口。

        Args:
            content: 用户输入，可以是单条消息或消息列表
            history: （可选）历史对话列表
            system_prompt: （可选）聊天风格或身份设定

        Returns:
            大模型生成的回复文本
        """
        # 构建prompt
        messages = []
        if isinstance(content, str):  # 单条文本
            if history:
                messages.extend(history)
            if system_prompt:
                # system prompt 应该置于开头
                messages.insert(0, BaseMessage(role="system", content=system_prompt))
            messages.append(BaseMessage(role="user", content=content))
        else:  # 一组消息（如多轮）
            messages = content if isinstance(content, list) else [content]
            if system_prompt:
                messages = [BaseMessage(role="system", content=system_prompt)] + messages

        # 调用LLM
        response = self.llm.invoke(messages)
        if hasattr(response, "content"):
            return response.content
        return str(response)

# 工具实例化 如需直接用:
# from langchain_community.chat_models import ChatTongyi
# llm = ChatTongyi()
# chat_tool = ChatTool(llm)
# reply = chat_tool.chat("你好，能聊聊AI吗？")
