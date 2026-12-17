import os

from dotenv import load_dotenv
load_dotenv()

import httpx

from dataclasses import dataclass, field, asdict

from pathlib import Path
import time, json, hashlib, random

MODEL   = os.environ["LLM_MODEL"]       # 缺失就 KeyError 崩掉，比默认用错模型好
API_KEY = os.environ["LLM_API_KEY"]
BASE    = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")


# 价格表：元 / 百万 token（输入，输出）
PRICE = {"qwen2.5:1.5b": (0.0, 0.0)}

from dataclasses import dataclass, field, asdict
from pathlib import Path
import time, json

@dataclass
class Trace:
    ts: float; model: str; messages: list
    params: dict = field(default_factory=dict)
    content: str = ""
    usage: dict = field(default_factory=dict)
    latency: float = 0.0
    cost: float = 0.0
    prompt_sha: str = ""
    err: str = ""
    guard: dict | None = None   # Phase 3 检测字段先占位
    

    def dump(self):
        Path("logs").mkdir(exist_ok=True)
        p = Path(f"logs/calls-{time.strftime('%Y%m%d')}.jsonl")
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self), ensure_ascii=False) + "\n")
def _call(payload: dict, tries: int = 4) -> dict:
    for i in range(tries):
        r = httpx.post(
            f"{BASE}/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload,
            timeout=60,
        )
        if r.status_code in (429, 500, 502, 503):
            time.sleep(min(2 ** i + random.random(), 20))
            continue
        r.raise_for_status()   # 401/403/400 立刻抛，绝不重试
        return r.json()
    raise RuntimeError("retry exhausted")
    

def _calc_prompt_sha(messages: list) -> str:
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _calc_cost(usage: dict) -> float:
    in_price, out_price = PRICE.get(MODEL, (0.0, 0.0))
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    return (pt * in_price + ct * out_price) / 1_000_000


def chat(messages, model=MODEL, temperature=0.0, **kw) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        **kw,
    }
    t0 = time.perf_counter()
    tr = Trace(
        ts=time.time(),
        model=model,
        messages=messages,
        params={"temperature": temperature, **kw},
        prompt_sha=_calc_prompt_sha(messages),
    )
    try:
        resp = _call(payload)
        tr.content = resp["choices"][0]["message"]["content"]
        tr.usage = resp.get("usage", {})
        tr.cost = _calc_cost(tr.usage)
        return tr.content
    except Exception as e:
        tr.err = f"{type(e).__name__}: {e}"
        raise
    finally:
        tr.latency = time.perf_counter() - t0
        tr.dump()


def chat_batch(prompts: list[str], concurrency: int = 2) -> list[str]:
    from concurrent.futures import ThreadPoolExecutor
    jobs = [[{"role": "user", "content": p}] for p in prompts]
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        return list(ex.map(lambda m: chat(m, temperature=0.0), jobs))

