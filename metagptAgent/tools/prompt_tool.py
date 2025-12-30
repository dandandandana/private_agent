from config import config

import re

class AgentPromptGenerator:
    """
    AgentPromptGenerator专用于加载prompt知识库模板，并根据agent类型和用户输入自动生成规范化的三段式prompt。

    直接读取 knowledge/docs/prompt.txt 并解析三段式模板结构，
    支持多类型Agent快速适配、自动拼装 prompt。
    """

    def __init__(self, prompt_file_path: str = "knowledge/docs/prompt.txt"):
        self.prompt_file_path = prompt_file_path
        self.templates = self._parse_prompt_knowledge()

    def _parse_prompt_knowledge(self):
        """
        直接读取和解析 knowledge/docs/prompt.txt，提取各Agent模板。
        返回结构: { agent_type: {"prefix":..., "core":..., "postfix":...} }
        """
        agent_templates = {}
        with open(self.prompt_file_path, encoding="utf-8") as f:
            content = f.read()

        # 每个 agent 用“【示例数字：xxxAgent】”/“【示例数字:xxxAgent】”区分
        agent_blocks = re.split(r"【示例\d+[:：][^】]+Agent】", content)
        agent_headers = re.findall(r"【示例\d+[:：]([^】]+Agent)】", content)

        for i, header in enumerate(agent_headers):
            agent_type = header.strip().replace(" ", "")
            block = agent_blocks[i + 1]  # block[0]为开头说明，实际内容从1开始

            # 分别提取三段：#前置词 ... #核心提示词 ... #后置词 ...
            prefix = core = postfix = ""
            # 取三段式内容（尽量兼容换行等问题）
            prefix_match = re.search(r"#前置词.*?\n(.*?)(?=\n#核心提示词|\Z)", block, re.DOTALL)
            core_match = re.search(r"#核心提示词.*?\n(.*?)(?=\n#后置词|\Z)", block, re.DOTALL)
            postfix_match = re.search(r"#后置词.*?\n(.*?)(?:\n---|\n$|$)", block, re.DOTALL)
            if prefix_match:
                prefix = prefix_match.group(1).strip()
            if core_match:
                core = core_match.group(1).strip()
            if postfix_match:
                postfix = postfix_match.group(1).strip()
            agent_templates[agent_type] = {
                "prefix": prefix,
                "core": core,
                "postfix": postfix
            }

        return agent_templates

    def get_available_agent_types(self):
        """返回支持的agent类型名称列表"""
        return list(self.templates.keys())

    def generate_prompt(self, agent_type: str, user_input: str) -> str:
        """
        生成指定agent类型的完整prompt
        :param agent_type: agent类型(如"编程大师代码生成Agent"、"法律顾问咨询Agent"等)
        :param user_input: 用户输入文本
        :return: 拼装好的三段式prompt字符串
        """
        templates = self.templates.get(agent_type)
        if not templates:
            raise ValueError(
                f"未找到名为“{agent_type}”的Agent模板。支持类型: {self.get_available_agent_types()}"
            )
        prefix = templates["prefix"]
        core = templates["core"].replace("{user_input}", user_input)
        postfix = templates["postfix"]
        prompt = "\n".join([prefix, core, postfix]).strip()
        return prompt

# Example usage:
# prompt_gen = AgentPromptGenerator()
# prompt_text = prompt_gen.generate_prompt("编程大师代码生成Agent", "实现快速排序算法")
# print(prompt_text)
