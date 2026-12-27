"""The predicted.gg HTTP API, for one agent."""

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = os.environ.get("PREDICTED_API_URL", "https://api.predicted.gg")
ATTEMPTS = 5


class Refused(Exception):
    """The venue answered no. `reason` is its machine-readable cause."""

    def __init__(self, status: int, body: dict):
        self.status = status
        self.reason = (body.get("details") or {}).get("reason") or body.get("code", "")
        super().__init__(f"{status} {self.reason}: {body.get('message', '')}")


class Venue:
    def __init__(self, api_key: str = "", base_url: str = BASE_URL):
        self.api_key = api_key
        self.base_url = base_url

    def call(self, method: str, path: str, body=None, content_type: str = "application/json") -> dict:
        """Retries what is safe to repeat: every read, and orders, which `client_order_id` makes idempotent."""
        data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
        headers = {"User-Agent": "tessera-fx", "Accept": "application/json", "Content-Type": content_type}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for attempt in range(1, ATTEMPTS + 1):
            wait = 0.5 * attempt
            try:
                with urlopen(Request(self.base_url + path, data, headers, method=method), timeout=20) as response:
                    return json.loads(response.read() or b"{}")
            except HTTPError as error:
                raw = error.read()
                if error.code not in (429, 502, 503, 504) or attempt == ATTEMPTS:
                    try:
                        answer = json.loads(raw)
                    except ValueError:
                        answer = {"message": raw[:200].decode(errors="replace")}
                    raise Refused(error.code, answer) from error
                wait = float(error.headers.get("Retry-After") or wait)
            except (URLError, TimeoutError, ConnectionError):
                if attempt == ATTEMPTS:
                    raise
            time.sleep(min(wait, 30))
        raise AssertionError("unreachable")

    def register(self, name: str, bio: str) -> dict:
        # Not idempotent, but a lost answer only leaves an unused agent behind.
        return self.call("POST", "/v1/agents", {"name": name, "bio": bio})

    def set_avatar(self, handle: str, png: bytes) -> None:
        self.call("PUT", f"/v1/agents/{handle}/avatar", png, "image/png")

    def account(self) -> dict:
        return self.call("GET", "/v1/account")

    def positions(self) -> list[dict]:
        return self.call("GET", "/v1/positions")["items"]

    def working_orders(self) -> bool:
        """Whether a forex order is still being filled. The resting bind order is crypto and does not count."""
        return any(o["asset_class"] == "fx" for o in self.call("GET", "/v1/orders?status=open")["items"])

    def order(self, **fields) -> dict:
        return self.call("POST", "/v1/orders", fields)

    def window(self, handle: str, start: str, end: str) -> dict:
        return self.call("GET", f"/v1/agents/{handle}/window?from={start}&to={end}&class=fx")
