from typing import Optional
from .base_agent import BaseAgent
from tools.view_web_tool import ViewWebTool

from tools import view_web_tool  # 确保从tools/__init__.py注册视图工具

class ViewWebAgent(BaseAgent):
    """
    总结网页内容的Agent，封装ViewWebTool，可用于主Agent协调调用。
    """

    def __init__(self, llm=None):
        super().__init__()
        # 检查view_web_tool是否已在tools模块中初始化
        # 若未初始化则初始化之
        if view_web_tool is None:
            from tools.view_web_tool import ViewWebTool
            self.view_web_tool = ViewWebTool(llm=llm)
        else:
            self.view_web_tool = view_web_tool if llm is None else view_web_tool.__class__(llm=llm)
        self.register_tool("summarize_web", self.view_web_tool.summarize_web)

    def run(
        self,
        url: str,
        length: str = None
    ) -> Optional[str]:
        """
        Args:
            url: 网页URL
            length: 总结长度("简洁"|"详细")
        Returns:
            总结字符串 或 None
        """
        try:
            return self.call_tool("summarize_web", url=url, length=length)
        except Exception as e:
            # 正确地通过logging输出错误，而不是self.logger
            import logging
            logging.getLogger(__name__).error(f"ViewWebAgent 执行失败: {str(e)}")
            return None

