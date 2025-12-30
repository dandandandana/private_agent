from config import config
import redis
from typing import Optional

# 初始化 Redis 连接（单例）
_redis_client = None
def get_redis_client():
    global _redis_client
    if _redis_client is None:
        pool = redis.ConnectionPool(
            host=config.REDIS_HOST,
            port=config.REDIS_PORT,
            db=config.REDIS_DB,
            password=config.REDIS_PASSWORD,
            socket_timeout=config.REDIS_TIMEOUT / 1000,  # config里的单位是ms，redis用s
            decode_responses=True,
        )
        _redis_client = redis.StrictRedis(connection_pool=pool)
    return _redis_client

def verify_token(token: str) -> bool:
    """
    校验token是否有效（token已由后端写入redis，只需判断是否存在）
    """
    if not token:
        return False
    r = get_redis_client()
    # 假设token作为key存储，可以根据实际情况调整（如存到set/session等）
    return r.exists(token) == 1

def get_user_by_token(token: str) -> Optional[str]:
    """
    通过token获取关联用户信息（如user_id/username等，假设存储结构: redis.set(token, user_info)）
    """
    if not token:
        return None
    r = get_redis_client()
    user_info = r.get(token)
    return user_info


