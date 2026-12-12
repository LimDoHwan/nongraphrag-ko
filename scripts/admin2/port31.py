# [admin2] 31B 인스턴스 고르기(2026-12-12, 공유 문서 123.1). .env 의 GEMMA_URL(8000)에서 포트만 바꾼다. 주소·쿠키는 출력하지 않는다.
"""use(port): 이 프로세스의 GEMMA_URL 을 그 포트로 바꾼다(LLMClient 를 만들기 전에 부른다).
clients(ports): 포트마다 LLMClient 를 만들어 돌려주고, 각 인스턴스가 gemma-4-31B-it 를 서빙하는지 확인한다."""
import os
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
_BASE = dotenv_values(ROOT / ".env").get("GEMMA_URL") or os.environ.get("GEMMA_URL", "")
assert ":8000/" in _BASE, "GEMMA_URL 이 8000 포트 꼴이 아니다"


def url(port):
    return _BASE.replace(":8000/", f":{int(port)}/")


def use(port):
    os.environ["GEMMA_URL"] = url(port)


def ports_from_env(default="8000,8001"):
    return [int(p) for p in os.environ.get("A2_PORTS", default).split(",") if p.strip()]


def clients(ports):
    import httpx
    from src.track_01.common.llm_client import LLMClient
    out = []
    for p in ports:
        c = LLMClient(); c.url = url(p)
        base = c.url.split("/v1/")[0].rstrip("/")
        served = [m["id"] for m in httpx.Client(trust_env=False, timeout=10).get(base + "/v1/models", headers=c.headers).json()["data"]]
        assert c.model == "gemma-4-31B-it" and c.model in served, f"{p}: gemma-4-31B-it 를 서빙하지 않는다: {served}"
        out.append(c)
    return out
