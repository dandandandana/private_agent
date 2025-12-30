# metagptAgent/agents/main_agent.py
from typing import List, Optional, Any

from preferences import ReplyPreferences
from .base_agent import BaseAgent
from .intent_agent import IntentAgent
from .knowledge_agent import KnowledgeAgent
from langchain_core.messages import HumanMessage, AIMessage
from config import config
from langchain_community.chat_models import ChatTongyi

from .check_agent import CheckAgent
from .work_agent import WorkAgent

from typing import List as _RagList, Optional as _RagOptional
from tools import rag_tool
from agents.merge_search_agent import MergeSearchAgent

# 引入 PromptAgent
from agents.prompt_agent import PromptAgent

class MainAgent(BaseAgent):
    """
    主Agent，优化工作流程：
    1. 优先在MainAgent里直接判断简单短问题直接分agent,
    2. 对于较复杂/长输入，再触发check_agent判断需要什么agent,
    3. 剩余流程不变（工作流执行与整合输出）
    """

    def __init__(self, llm: ChatTongyi):
        super().__init__()
        # 修复 tools/__init__.py 对 chat_tool 初始化的 bug
        from tools import ChatTool
        from tools import chat_tool as _global_chat_tool
        if _global_chat_tool is None:
            import tools
            tools.chat_tool = ChatTool(llm)
        self.llm = llm
        self.intent_agent = IntentAgent(llm=llm)
        self.register_agent("intent_agent", self.intent_agent)
        self.register_agent("knowledge_agent", KnowledgeAgent())
        self.register_agent("check_agent", CheckAgent())
        self.register_agent("work_agent", WorkAgent())
        self.register_agent("merge_search_agent", MergeSearchAgent(llm=llm))
        self.register_agent("prompt_agent", PromptAgent())  # 注册PromptAgent
        self.rag_tool = rag_tool
        self.conversation_history: List[Any] = []

    def rag_run(
        self,
        query: str,
        action: str = "search",
        texts: _RagOptional[_RagList[str]] = None,
        metadatas: _RagOptional[_RagList[dict]] = None,
        top_k: _RagOptional[int] = None
    ) -> _RagOptional[_RagList[str]]:
        try:
            if action == "search":
                return self.rag_tool.similarity_search(query=query, top_k=top_k)
            elif action == "embed":
                if texts:
                    self.rag_tool.embed_document(texts=texts, metadatas=metadatas)
                    return ["✅ 文档已嵌入知识库"]
                else:
                    self.logger.error("嵌入文档时 texts 参数不能为空")
                    return None
            elif action == "clear":
                self.rag_tool.clear_database()
                return ["✅ 向量数据库已清空"]
            else:
                self.logger.error(f"未知操作: {action}")
                return None
        except Exception as e:
            self.logger.error(f"RAG相关功能执行失败: {str(e)}")
            return None

    def build_prompt(
            self,
            user_input: str,
            agent_outputs: Optional[List[str]] = None,
            agent_type: Optional[str] = None
    ) -> str:
        """
        优化：若是给编程/PromptAgent类agent生成提示，直接走prompt_agent生成专业提示，否则走原先通用拼接prompt
        """
        # 优化点1：detect programming or "prompt_agent"场景
        if agent_type == "prompt":
            # 直接调用 PromptAgent 提示词生成
            prompt_agent = self._get_agent_instance("prompt_agent")
            if prompt_agent:
                # PromptAgent假定有 generate_prompt(user_input, agent_outputs) 方法
                # Fallback: 若没有 generate_prompt，可直接用 run 方法
                try:
                    if hasattr(prompt_agent, "generate_prompt"):
                        return prompt_agent.generate_prompt(user_input, agent_outputs)
                    else:
                        # 兼容只实现了run接口的PromptAgent
                        return prompt_agent.run(user_input=user_input, agent_outputs=agent_outputs) or f"{user_input}"
                except Exception as e:
                    self.logger.warning(f"PromptAgent 生成提示词失败: {str(e)}，降级为基础拼接")
        # 其他agent或常规串联
        base_prompt = f"用户：{user_input}"
        if agent_outputs:
            for idx, summary in enumerate(agent_outputs, 1):
                base_prompt += f"\n\nStep {idx} 的信息：\n- {summary}"
        if config.LLM_DEEP_THINKING:
            return f"{base_prompt}\n\n请基于以上信息进行深度思考，提供详细解答。"
        return f"{base_prompt}\n\n请基于以上信息简洁回答。"

    def _get_agent_instance(self, agent_name: str):
        lower_agent = agent_name.lower()
        if lower_agent in self.agents:
            return self.agents[lower_agent]
        elif lower_agent == "rag":
            return self.rag_tool
        else:
            return None

    def _call_graph_agent(self, node: dict, prev_outputs: dict, user_input: str, messages: List[Any]) -> Any:
        name = node.get("name") or node.get("agent")
        agent_type = str(name).lower()
        last_output = None
        prev_node_id = node.get("prev_id")
        if prev_node_id is not None and prev_outputs is not None:
            for k in prev_outputs:
                if k == prev_node_id or k == node.get("prev_name"):
                    last_output = prev_outputs[k]
                    break
            if not last_output and prev_outputs:
                last_output = list(prev_outputs.values())[-1]

        if agent_type == "intent":
            return self.intent_agent.run(user_input=user_input, history=messages)
        elif agent_type == "check":
            prior_intent = last_output if isinstance(last_output, str) else None
            intent_arg = prior_intent or None
            return self.call_agent("check_agent", user_input=user_input, intent=intent_arg, history=messages)
        elif agent_type == "knowledge":
            if config.KNOWLEDGE_ENABLE:
                query_val = user_input if not last_output else last_output
                results = self.call_agent(
                    "knowledge_agent",
                    query=query_val,
                    action="search"
                )
                if results:
                    return results
            return None
        elif agent_type == "rag":
            rag_query = user_input if not last_output else last_output
            rag_results = self.rag_run(
                query=rag_query,
                action="search",
                top_k=getattr(config, "RAG_TOP_K", 5)
            )
            if rag_results:
                return rag_results
            return None
        elif agent_type in ("merge_search", "search", "view_web"):
            if config.LLM_ENABLE_SEARCH:
                ms_query = user_input if not last_output else last_output
                search_result = self.call_agent(
                    "merge_search_agent",
                    query=ms_query,
                    length=config.SUMMARY_DEFAULT_LENGTH,
                    num_results=config.SEARCH_DEFAULT_NUM_RESULTS
                )
                return search_result
            return None
        elif agent_type == "summary":
            if last_output:
                return last_output
            else:
                return "\n".join([m.content for m in messages if hasattr(m, "content")])
        elif agent_type == "prompt":
            prompt_input = user_input if not last_output else last_output
            prompt_agent = self._get_agent_instance("prompt_agent")
            if prompt_agent:
                # 优化：直接用PromptAgent生成提示
                try:
                    if hasattr(prompt_agent, "generate_prompt"):
                        return prompt_agent.generate_prompt(prompt_input)
                    else:
                        return prompt_agent.run(user_input=prompt_input, history=messages)
                except Exception as e:
                    self.logger.warning(f"PromptAgent生成提示失败: {str(e)}，降级为空字符串")
                    return ""
            return ""
        else:
            return None

    def _determine_quick_agent(self, user_input: str) -> Optional[str]:
        """
        如果用户输入足够短且易于直接判断，则直接返回对应agent名，否则返回None
        """
        normalized_input = user_input.strip().lower()
        # 设置阈值：如果太短（比如8个字/16个字符以内），直接判断
        quick_short_max_len = getattr(config, "QUICK_SHORT_MAX_LEN", 16)
        if len(normalized_input) <= quick_short_max_len:
            # 可根据常见高频短指令优化
            if normalized_input in {"天气", "今天天气", "天气怎么样", "weather"}:
                return "merge_search"
            if normalized_input.startswith("查") or normalized_input.startswith("search"):
                return "merge_search"
            if "知识库" in normalized_input:
                return "rag"
            if normalized_input.startswith("prompt "):
                return "prompt"
            if normalized_input == "prompt":
                return "prompt"
            # 可继续添加常见单一句子
        # 简单双参数格式直接调 Rag
        if normalized_input.startswith("知识库 "):
            return "rag"
        if normalized_input.startswith("prompt "):
            return "prompt"
        return None

    def run(
            self,
            user_input: str,
            messages: List[Any]
    ) -> Optional[str]:
        """
        优化后的流程：
        1. 优先main_agent直接判断：如果用户输入足够短/能直接决策，直接调用对应agent，返回对应结果。
        2. 否则走intent_agent总结和check_agent判断agent（原逻辑不变）。
        """

        try:
            # 0. 优先判断是否可以直接分agent（简短明确请求直接路由，不走后续复杂工作流）
            quick_agent = self._determine_quick_agent(user_input)
            if quick_agent is not None:
                # 直接调用相关agent并返回
                if quick_agent == "merge_search":
                    search_result = self.call_agent(
                        "merge_search_agent",
                        query=user_input,
                        length=getattr(config, "SUMMARY_DEFAULT_LENGTH", 200),
                        num_results=getattr(config, "SEARCH_DEFAULT_NUM_RESULTS", 5)
                    )
                    msg = self.build_prompt(user_input, agent_outputs=[str(search_result)], agent_type=quick_agent)
                    response = self.llm.invoke(msg)
                    if response and hasattr(response, 'content'):
                        original_content = response.content
                        response.content = ReplyPreferences.apply_preferences(original_content)
                        messages.append(HumanMessage(content=user_input))
                        messages.append(AIMessage(content=response.content))
                        return response.content
                    messages.append(HumanMessage(content=user_input))
                    messages.append(AIMessage(content=str(response)))
                    return str(response)
                elif quick_agent == "rag":
                    rag_results = self.rag_run(query=user_input, action="search", top_k=getattr(config, "RAG_TOP_K", 5))
                    response = self.llm.invoke(self.build_prompt(user_input, agent_outputs=[str(rag_results)], agent_type=quick_agent))
                    if response and hasattr(response, "content"):
                        original_content = response.content
                        response.content = ReplyPreferences.apply_preferences(original_content)
                        messages.append(HumanMessage(content=user_input))
                        messages.append(AIMessage(content=response.content))
                        return response.content
                    messages.append(HumanMessage(content=user_input))
                    messages.append(AIMessage(content=str(response)))
                    return str(response)
                elif quick_agent == "prompt":
                    # 优化此处提示，直接由prompt_agent生成最终提示词，而不是拼接user_input与agent_outputs，再交给llm
                    prompt_agent = self._get_agent_instance("prompt_agent")
                    try:
                        # 假设 PromptAgent 有 generate_prompt 方法，优先用该方法
                        if hasattr(prompt_agent, "generate_prompt"):
                            prompt_text = prompt_agent.generate_prompt(user_input)
                        else:
                            # fallback: 若没有该方法则直接 run
                            prompt_text = prompt_agent.run(user_input=user_input, history=messages)
                    except Exception as e:
                        self.logger.warning(f"PromptAgent 直接生成提示失败: {str(e)}，退回到输入本身")
                        prompt_text = user_input

                    response = self.llm.invoke(prompt_text)
                    if response and hasattr(response, "content"):
                        original_content = response.content
                        response.content = ReplyPreferences.apply_preferences(original_content)
                        messages.append(HumanMessage(content=user_input))
                        messages.append(AIMessage(content=response.content))
                        return response.content
                    messages.append(HumanMessage(content=user_input))
                    messages.append(AIMessage(content=str(response)))
                    return str(response)
                # 若添加更多类别，亦可此处扩展

            # 1. IntentAgent - always run with user_input + history
            intent_summary = self.intent_agent.run(user_input=user_input, history=messages)

            # 2. CheckAgent - run with intent (from intent_summary or None)
            messages_for_check = messages.copy() if messages else []
            if intent_summary:
                messages_for_check.append(HumanMessage(content=f"[意图总结]: {intent_summary}"))
            check_result = self.call_agent(
                "check_agent",
                user_input=user_input,
                intent=intent_summary,
                history=messages_for_check
            )
            self.logger.debug(f"CheckAgent返回: {check_result}")

            # 3. 标准化check_result输出成 list[str]
            check_agents = None
            if isinstance(check_result, dict):
                if not ("chosen_agent" in check_result or "chosen_agents" in check_result):
                    self.logger.warning(f"CheckAgent未能产生有效判定: {check_result}，直接启用merge_search_agent")
                    check_agents = ["merge_search"]
                else:
                    if "chosen_agents" in check_result and check_result["chosen_agents"]:
                        check_agents = check_result["chosen_agents"]
                    elif "chosen_agent" in check_result and check_result["chosen_agent"]:
                        check_agents = [check_result["chosen_agent"]]
            elif isinstance(check_result, list):
                check_agents = check_result
            else:
                self.logger.warning(f"CheckAgent返回未知类型: {type(check_result)}, 取merge_search")
                check_agents = ["merge_search"]

            if not check_agents or not isinstance(check_agents, list):
                check_agents = ["merge_search"]

            # 4. WorkAgent - user_input, agent_list, intent, check_result, history（匹配@agents/work_agent.py要求参数，不能多不能少）
            workflow_output = self.call_agent(
                "work_agent",
                user_input=user_input,
                agent_list=check_agents,
                intent=intent_summary,
                check_result=check_result,
                history=messages
            )

            # 确认workflow输出标准结构
            if not isinstance(workflow_output, dict) or "nodes" not in workflow_output or "edges" not in workflow_output:
                self.logger.warning(f"WorkAgent生成工作流图失败: {workflow_output}，兜底merge_search")
                check_agents = ["merge_search"]
                workflow_output = {
                    "nodes": [{"id": 0, "name": "merge_search"}],
                    "edges": [],
                    "start": 0,
                    "end": 0,
                }

            nodes = workflow_output.get("nodes", [])
            edges = workflow_output.get("edges", [])
            start_idx = workflow_output.get("start", 0)
            end_idx = workflow_output.get("end", len(nodes) - 1)
            agent_id_mapping = workflow_output.get("agent_id_mapping", {})
            id_to_agent = agent_id_mapping.get("id_to_agent", {}) if agent_id_mapping else {}

            def find_main_path_by_id(nodes, edges, start_idx, end_idx):
                id_set = set(node["id"] for node in nodes)
                path = [start_idx]
                current = start_idx
                visited = set([start_idx])
                while current != end_idx:
                    found = False
                    for edge in edges:
                        if (
                            isinstance(edge, dict)
                            and edge.get("from") == current
                            and edge.get("to") not in visited
                            and edge.get("to") in id_set
                        ):
                            path.append(edge["to"])
                            current = edge["to"]
                            visited.add(current)
                            found = True
                            break
                    if not found:
                        break
                return path

            path_ids = find_main_path_by_id(nodes, edges, start_idx, end_idx)
            if not path_ids or len(path_ids) == 0:
                path_ids = [node["id"] for node in nodes]

            id_to_node = {node["id"]: node for node in nodes}

            agent_outputs = []
            prev_outputs = {}

            for idx in path_ids:
                node = id_to_node.get(idx)
                if node is None:
                    self.logger.warning(f"节点id {idx} 未在nodes中找到，跳过。")
                    continue
                agent_result = self._call_graph_agent(node, prev_outputs, user_input, messages)
                node_key = node.get("name") or idx
                prev_outputs[node_key] = agent_result
                agent_outputs.append(agent_result)

            # 优化提示逻辑：如果最终工作流中有 prompt_agent/编程agent，生成最终提示时优先交给 PromptAgent 处理
            # 这里判断 path_ids 最后一个节点是不是 prompt_agent
            last_agent_type = None
            if path_ids and path_ids[-1]:
                last_node = id_to_node.get(path_ids[-1])
                if last_node:
                    last_agent_type = str(last_node.get("name") or last_node.get("agent") or "").lower()
            final_summaries = [str(x) for x in agent_outputs if x]
            if last_agent_type == "prompt":
                # 直接调用 PromptAgent 生成提示词
                prompt = self.build_prompt(user_input, agent_outputs=final_summaries, agent_type="prompt")
            else:
                prompt = self.build_prompt(user_input, agent_outputs=final_summaries)

            response = self.llm.invoke(prompt)
            if response and hasattr(response, 'content'):
                original_content = response.content
                response.content = ReplyPreferences.apply_preferences(original_content)
                messages.append(HumanMessage(content=user_input))
                messages.append(AIMessage(content=response.content))
                return response.content

            messages.append(HumanMessage(content=user_input))
            messages.append(AIMessage(content=str(response)))
            return str(response)
        except Exception as e:
            self.logger.error(f"MainAgent执行失败: {str(e)}")
            return f"处理请求时发生错误: {str(e)}"

