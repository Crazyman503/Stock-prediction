import os
import json
import redis

def get_redis():
    return redis.Redis(
        host=os.environ.get("REDIS_HOST", "redis"),
        port=int(os.environ.get("REDIS_PORT", 6379)),
        decode_responses=True
    )

def get_cached(key: str):
    try:
        r = get_redis()
        data = r.get(key)
        if data:
            return json.loads(data)
        return None
    except Exception:
        return None

def set_cached(key: str, data, expire_seconds: int = 3600):
    try:
        r = get_redis()
        r.setex(key, expire_seconds, json.dumps(data, default=str))
    except Exception:
        pass

def invalidate_cache(key: str):
    try:
        r = get_redis()
        r.delete(key)
    except Exception:
        pass