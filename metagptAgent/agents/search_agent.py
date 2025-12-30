# metagptAgent/agents/search_agent.py
from typing import Optional, List
from .base_agent import BaseAgent
from tools import search_tool  # 导入已初始化的搜索工具实例


class SearchAgent(BaseAgent):
    """搜索代理，负责调用搜索工具获取信息"""

    def __init__(self):
        super().__init__()
        # 注册搜索工具的search方法（工具名与调用时一致）
        self.register_tool("search", search_tool.search)

    def run(
            self,
            query: str,
            num_results: int = 3
    ) -> Optional[List[str]]:
        """
        执行搜索并返回结果

        Args:
            query: 搜索关键词
            num_results: 期望返回的结果数量

        Returns:
            搜索结果列表（每个元素为格式化的结果字符串），失败时返回None
        """
        try:
            # 调用注册的搜索工具，自动触发BaseAgent的重试机制
            results = self.call_tool(
                tool_name="search",
                query=query,
                num_results=num_results
            )
            return results
        except Exception as e:
            self.logger.error(f"SearchAgent执行失败: {str(e)}")
            return None