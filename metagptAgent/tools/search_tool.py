import requests
from typing import Optional, List
from config import config
from requests.exceptions import SSLError, ConnectionError, Timeout

class SearchTool:
    def __init__(self):
        self.api_key = config.SEARCH_API_KEY
        self.base_url = "https://serpapi.com/search"
        self.timeout = 15  # 延长超时时间，避免网络延迟导致的错误
        # 配置代理（如需）- 从config读取，不硬编码
        self.proxies = self._get_proxies()

    def _get_proxies(self) -> Optional[dict]:
        """从环境变量获取代理配置（可选）"""
        if hasattr(config, 'SEARCH_PROXIES') and config.SEARCH_PROXIES:
            return config.SEARCH_PROXIES
        return None

    def search(self, query: str, num_results: int = 3) -> Optional[List[str]]:
        """执行搜索并返回结果片段（不关闭SSL验证）"""
        if not config.LLM_ENABLE_SEARCH:
            return None

        if not self.api_key:
            print("❌ 搜索失败：未配置SEARCH_API_KEY")
            return None

        params = {
            "q": query,
            "api_key": self.api_key,
            "num": num_results,
            "engine": "google",
            "no_cache": True  # 禁用缓存，确保获取最新结果
        }

        try:
            # 保持SSL验证开启（verify=True，默认值）
            response = requests.get(
                self.base_url,
                params=params,
                timeout=self.timeout,
                proxies=self.proxies,
                # 显式指定CA证书路径（解决部分环境证书问题）
                verify=requests.certs.where()
            )

            # 检查HTTP状态码
            response.raise_for_status()

            # 解析结果（根据SerpAPI返回格式调整）
            result = response.json()
            if "organic_results" not in result:
                return ["未找到相关搜索结果"]

            # 提取有价值的信息片段
            snippets = []
            for item in result["organic_results"][:num_results]:
                title = item.get("title", "无标题")
                snippet = item.get("snippet", "无描述")
                link = item.get("link", "无链接")
                snippets.append(f"标题：{title}\n描述：{snippet}\n链接：{link}\n")

            return snippets

        except SSLError as e:
            print(f"🔒 SSL证书错误：{str(e)}")
            print("   建议：1. 更新certifi库；2. 检查网络是否信任SerpAPI证书；3. 配置正确代理")
            return None
        except ConnectionError:
            print("📡 网络连接错误：无法连接到SerpAPI服务器")
            return None
        except Timeout:
            print("⏳ 搜索超时：服务器未在规定时间内响应")
            return None
        except Exception as e:
            print(f"❌ 搜索工具错误：{str(e)}")
            return None