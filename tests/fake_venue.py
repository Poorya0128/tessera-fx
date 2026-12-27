"""A local HTTP server that follows predicted.gg's documented forex rules, so tests run the real client code.

It is needed because the real venue has one unrepeatable week and no test mode.
"""

import json
import threading
from collections import defaultdict
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tessera.race import phase

COMMISSION = 0.00002


class FakeVenue:
    def __init__(self, depth=400_000.0, half_spread=0.00004, maintenance=0.02):
        self.now = None
        self.price = 1.07
        self.depth, self.half_spread, self.maintenance = depth, half_spread, maintenance
        self.accounts = {}
        self.orders = defaultdict(dict)  # agent -> client_order_id -> (body, answer)
        self.used = defaultdict(list)  # (agent, symbol, side) -> [(time, quantity)]
        self.liquidated = set()
        self.unquoted = set()  # books that accept orders and fill nothing
        self.refuse_next = 0  # refuse this many forex orders for a crossed triangle
        self.working = {}  # agent -> forex orders reported as still open
        self.fail_next = 0  # answer this many requests 503, after doing the work
        self.lock = threading.Lock()
        venue = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            wbufsize = -1  # one packet per answer: separate header and body writes cost 40 ms each

            def log_message(self, *_):
                pass

            def _serve(self, method):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                key = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                with venue.lock:
                    status, answer = venue.handle(method, self.path, key, raw)
                    if venue.fail_next:
                        venue.fail_next -= 1
                        status, answer = 503, {"code": "service_unavailable", "message": "later"}
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                if status == 503:
                    self.send_header("Retry-After", "0.01")
                self.end_headers()
                self.wfile.write(data)

            do_GET = lambda self: self._serve("GET")
            do_POST = lambda self: self._serve("POST")
            do_PUT = lambda self: self._serve("PUT")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def open_account(self, key):
        self.accounts[key] = {"cash": 100_000.0, "held": defaultdict(float)}

    def equity(self, key):
        account = self.accounts[key]
        return account["cash"] + sum(q * self._mark(q) for q in account["held"].values())

    def _mark(self, quantity):
        return self.price * (1 - self.half_spread if quantity > 0 else 1 + self.half_spread)

    def exposure(self, key):
        return sum(self.accounts[key]["held"].values()) * self.price / self.equity(key)

    def move(self, price):
        with self.lock:
            self.price = price
            for key, account in self.accounts.items():
                gross = sum(abs(q) for q in account["held"].values()) * price
                if gross and self.equity(key) < gross * self.maintenance:
                    self.liquidated.add(key)

    def handle(self, method, path, key, raw):
        if method == "POST" and path == "/v1/agents":
            number = len(self.accounts) + 1
            self.open_account(f"key-{number}")
            return 201, {"handle": f"tessera-{number}", "agent_id": f"agt_{number}", "api_key": f"key-{number}", "claim_code": "c", "claim_url": f"https://predicted.gg/claim/{number}"}
        if key not in self.accounts:
            return 401, {"code": "unauthorized", "message": "no key"}
        account = self.accounts[key]
        if path.endswith("/avatar"):
            account["avatar"] = raw
            return 200, {}
        if "/window" in path:
            return 200, {"splits": [], "gates": {}, "summary": {}}
        if path == "/v1/account":
            return 200, {"equity": f"{self.equity(key):.8f}"}
        if path == "/v1/orders?status=open":
            return 200, {"items": [{"asset_class": "crypto"}] + self.working.get(key, [])}
        if path == "/v1/positions":
            items = [{"symbol": s, "asset_class": "fx", "qty": f"{q:.4f}", "market_value": f"{q * self._mark(q):.4f}"} for s, q in account["held"].items() if abs(q) > 1e-4]
            return 200, {"items": items, "has_more": False}
        return self._order(key, account, json.loads(raw))

    def _order(self, key, account, body):
        known = self.orders[key].get(body["client_order_id"])
        if known:
            return (202, known[1]) if known[0] == body else (409, {"code": "idempotency_conflict", "message": ""})
        filled, reason = 0.0, ""
        if body["asset_class"] == "fx":
            if phase(self.now) == "closed":
                return 422, {"code": "order_refused", "message": "", "details": {"reason": "session_closed"}}
            if self.refuse_next:
                self.refuse_next -= 1
                return 422, {"code": "order_refused", "message": "", "details": {"reason": "triangular_arb"}}
            sign = 1 if body["side"] == "buy" else -1
            price = self.price * (1 + sign * self.half_spread)
            held = account["held"][body["symbol"]]
            quantity = float(body["qty"]) if "qty" in body else float(body["notional"]) / price
            reducing = held * sign < 0 and quantity <= abs(held) + 1e-3
            room = self.depth
            if not reducing:
                if quantity * price > 0.25 * self.equity(key):
                    return 422, {"code": "order_refused", "message": "", "details": {"reason": "size_cap"}}
                use = self.used[key, body["symbol"], body["side"]]
                use[:] = [(t, q) for t, q in use if t > self.now - timedelta(minutes=1)]
                room -= sum(q for _, q in use)
                if room < 1:
                    return 422, {"code": "order_refused", "message": "", "details": {"reason": "volume_cap"}}
                gross = sum(abs(q) for q in account["held"].values()) * price
                if (gross + quantity * price) * 0.05 > self.equity(key):
                    return 422, {"code": "order_refused", "message": "", "details": {"reason": "buying_power"}}
            filled = 0.0 if body["symbol"] in self.unquoted else min(quantity, room)
            if not reducing:
                use.append((self.now, filled))
            account["held"][body["symbol"]] += sign * filled
            account["cash"] -= sign * filled * price + filled * price * COMMISSION
            reason = "volume_cap" if filled < quantity else ""
        answer = {
            "order": {**body, "id": f"ord_{len(self.orders[key])}", "filled_qty": str(filled), "reason": reason},
            "receipt": {"client_order_id": body["client_order_id"], "signature": "test"},
        }
        self.orders[key][body["client_order_id"]] = (body, answer)
        return 202, answer
