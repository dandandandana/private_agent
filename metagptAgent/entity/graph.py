class AgentWorkflowGraph:
    """
    描述Agent调用工作流的有向图类（仅用于逻辑决策流程，不涉及具体调用或状态）。
    该类定义哪些Agent间可以如何顺序切换/衔接，辅助外部决策何时切换Agent类型，但不执行业务本身。
    """

    def __init__(self):
        # 定义各Agent节点和它们根据判断条件可能切换到的Agent（有向边）
        self.graph = {
            "check_agent": ["view_web", "summary", "merge_search", "rag", "knowledge"],  # 入口，依据判别结果分流
            "view_web": ["summary", "knowledge", "rag"],   # 获取网页后可能需要总结、补充知识或RAG融合
            "merge_search": ["summary", "knowledge", "rag"],   # 搜索后进入总结/知识/融合
            "rag": ["summary", "knowledge"],   # RAG内容后可进一步总结或加入知识
            "knowledge": ["summary"],          # 只用于知识后进一步总结
            "summary": [],                     # 总结一般为流程末端
            # 可补充新的agent类型和流转规则
        }

        # 也支持自定义起点和终点（如有需要）
        self.start_node = "check_agent"

    def get_next_agents(self, agent_name):
        """
        获取某Agent可切换到的下一步可选Agent列表。
        :param agent_name: 当前Agent名称
        :return: list[str], 下一个可选Agent名
        """
        return self.graph.get(agent_name, [])

    def is_valid_transition(self, from_agent, to_agent):
        """
        判断从from_agent转向to_agent是否合法。
        :param from_agent: 起点Agent名
        :param to_agent: 目标Agent名
        :return: bool
        """
        return to_agent in self.graph.get(from_agent, [])

    def all_agents(self):
        """返回所有定义的Agent节点名"""
        return list(self.graph.keys())

    def as_dict(self):
        """以字典形式导出整个工作流图结构"""
        return dict(self.graph)

