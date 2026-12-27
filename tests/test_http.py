import httpx
import pytest

from target_research_agent.mcp_servers._http import CachedHttpClient, UpstreamError

pytestmark = pytest.mark.anyio

URL = "https://api.example.com/data"


def make_client(handler, tmp_path, **kwargs):
    transport = httpx.MockTransport(handler)
    kwargs.setdefault("base_delay", 0.001)
    return CachedHttpClient(transport=transport, cache_path=tmp_path / "c.db", **kwargs)


async def test_retries_503_then_succeeds(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, text="ok")

    async with make_client(handler, tmp_path) as client:
        assert await client.get_text(URL) == "ok"
    assert len(calls) == 3


async def test_no_retry_on_400(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400, text="bad request")

    async with make_client(handler, tmp_path) as client:
        with pytest.raises(httpx.HTTPStatusError):
            await client.get_text(URL)
    assert len(calls) == 1


async def test_upstream_error_after_max_retries(tmp_path):
    def handler(request):
        return httpx.Response(500)

    async with make_client(handler, tmp_path, max_retries=2) as client:
        with pytest.raises(UpstreamError, match="HTTP 500"):
            await client.get_text(URL)


async def test_timeout_retries_then_upstream_error(tmp_path):
    def handler(request):
        raise httpx.ConnectTimeout("timed out")

    async with make_client(handler, tmp_path, max_retries=1) as client:
        with pytest.raises(UpstreamError, match="ConnectTimeout"):
            await client.get_text(URL)


async def test_cache_hit_avoids_second_request(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, text="cached body")

    async with make_client(handler, tmp_path) as client:
        assert await client.get_text(URL, params={"q": "kras"}) == "cached body"
        assert await client.get_text(URL, params={"q": "kras"}) == "cached body"
    assert len(calls) == 1


async def test_api_key_not_in_cache_key(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, text="secret data")

    async with make_client(handler, tmp_path) as client:
        await client.get_text(URL, params={"q": "x", "api_key": "AAA"})
        await client.get_text(URL, params={"q": "x", "api_key": "BBB"})
    assert len(calls) == 1


async def test_non_2xx_not_cached(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400)

    async with make_client(handler, tmp_path) as client:
        for _ in range(2):
            with pytest.raises(httpx.HTTPStatusError):
                await client.get_text(URL)
    assert len(calls) == 2
