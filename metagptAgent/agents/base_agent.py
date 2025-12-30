# metagptAgent/agents/base_agent.py
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable
from config import config
from entity.logger import agent_logger

class BaseAgent(ABC):
    """所有Agent的基类，提供工具调用、Agent调用及重试机制"""

    def __init__(self):
        self.logger = agent_logger  # 在实例属性中初始化logger，子类可直接继承
        self.tools: Dict[str, Callable] = {}  # 注册的工具 {工具名: 工具实例方法}
        self.sub_agents: Dict[str, 'BaseAgent'] = {}  # 注册的子Agent {Agent名: Agent实例}
        self.max_retries = config.MAX_RETRIES  # 从配置获取最大重试次数

    def register_tool(self, tool_name: str, tool: Callable):
        """注册工具（如搜索、总结工具）"""
        self.tools[tool_name] = tool
        self.logger.debug(f"已注册工具: {tool_name}")

    def register_agent(self, agent_name: str, agent: 'BaseAgent'):
        """注册子Agent（如SearchAgent、SummaryAgent）"""
        self.sub_agents[agent_name] = agent
        self.logger.debug(f"已注册子Agent: {agent_name}")

    def call_tool(self, tool_name: str, **kwargs) -> Optional[Any]:
        """调用已注册的工具，带重试机制"""
        if tool_name not in self.tools:
            self.logger.error(f"工具 {tool_name} 未注册")
            return None

        tool = self.tools[tool_name]
        for retry in range(self.max_retries):
            try:
                result = tool(**kwargs)
                self.logger.debug(f"工具 {tool_name} 调用成功 (重试次数: {retry})")
                return result
            except Exception as e:
                self.logger.warning(f"工具 {tool_name} 调用失败 (重试 {retry + 1}/{self.max_retries}): {str(e)}")
                if retry == self.max_retries - 1:
                    self.logger.error(f"工具 {tool_name} 达到最大重试次数，调用失败")
                    return None

    def call_agent(self, agent_name: str, **kwargs) -> Optional[Any]:
        """调用已注册的子Agent，带重试机制"""
        if agent_name not in self.sub_agents:
            self.logger.error(f"子Agent {agent_name} 未注册")
            return None

        agent = self.sub_agents[agent_name]
        for retry in range(self.max_retries):
            try:
                result = agent.run(**kwargs)  # 调用子Agent的run方法
                self.logger.debug(f"子Agent {agent_name} 调用成功 (重试次数: {retry})")
                return result
            except Exception as e:
                self.logger.warning(f"子Agent {agent_name} 调用失败 (重试 {retry + 1}/{self.max_retries}): {str(e)}")
                if retry == self.max_retries - 1:
                    self.logger.error(f"子Agent {agent_name} 达到最大重试次数，调用失败")
                    return None

    @abstractmethod
    def run(self, **kwargs) -> Optional[Any]:
        """抽象方法：子类必须实现具体业务逻辑"""
        raise NotImplementedError("子类必须实现run方法")