from agents.base_agent import BaseAgent
from tools import prompt_generator

class PromptAgent(BaseAgent):
    """
    基于BaseAgent的PromptAgent，专用于生成标准三段式Agent提示词。
    封装AgentPromptGenerator工具，支持工具/Agent统一管理与调用风格。
    """

    def __init__(self):
        super().__init__()
        self.prompt_generator = prompt_generator

    def run(self, agent_type: str, user_input: str, **kwargs) -> str:
        """
        依据 agent_type 和用户输入生成标准三段式Prompt。

        :param agent_type: agent类型名称（如 "编程大师代码生成Agent"）
        :param user_input: 用户输入内容
        :return: 拼装好的三段式Prompt字符串
        """
        return self.prompt_generator.generate_prompt(agent_type, user_input)

    def get_available_agent_types(self):
        """
        返回支持的Agent类型名称列表
        """
        return self.prompt_generator.get_available_agent_types()

# 单例PromptAgent实例
prompt_agent = PromptAgent()

def generate_agent_prompt(agent_type: str, user_input: str) -> str:
    """
    兼容用法：直接通过方法生成三段式prompt
    """
    return prompt_agent.run(agent_type=agent_type, user_input=user_input)

