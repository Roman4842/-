"""Мінімальний клієнт Bybit API v5 (USDT-перпетуали, category=linear).

Без сторонніх SDK — лише requests. Підпис запитів: HMAC-SHA256 від
timestamp + api_key + recv_window + (query string | JSON body).
Документація: https://bybit-exchange.github.io/docs/v5/intro
"""
from __future__ import annotations

import hashlib
import hmac
import json
import time
from decimal import Decimal, ROUND_DOWN
from urllib.parse import urlencode

import pandas as pd
import requests

MAINNET = "https://api.bybit.com"
TESTNET = "https://api-testnet.bybit.com"


class BybitError(RuntimeError):
    def __init__(self, code: int, msg: str):
        super().__init__(f"Bybit error {code}: {msg}")
        self.code = code


def sign(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def round_step(value: float, step: str | float) -> float:
    """Округлення ВНИЗ до кроку біржі (qtyStep / tickSize)."""
    st = Decimal(str(step))
    return float((Decimal(str(value)) / st).to_integral_value(rounding=ROUND_DOWN) * st)


class BybitClient:
    def __init__(self, api_key: str = "", api_secret: str = "", testnet: bool = True,
                 recv_window: int = 5000, session: requests.Session | None = None):
        self.key = api_key
        self.secret = api_secret
        self.base = TESTNET if testnet else MAINNET
        self.recv_window = str(recv_window)
        self.s = session or requests.Session()

    # ------------------------------------------------------------------ http
    def _request(self, method: str, path: str, params: dict | None = None, auth: bool = False) -> dict:
        params = {k: v for k, v in (params or {}).items() if v is not None}
        headers = {"Content-Type": "application/json"}
        url = self.base + path
        if method == "GET":
            payload = urlencode(params)
            if payload:
                url += "?" + payload
            body = None
        else:
            payload = json.dumps(params, separators=(",", ":"))
            body = payload
        if auth:
            if not self.key or not self.secret:
                raise BybitError(-1, "API ключі не задані (BYBIT_API_KEY / BYBIT_API_SECRET)")
            ts = str(int(time.time() * 1000))
            headers.update({
                "X-BAPI-API-KEY": self.key,
                "X-BAPI-TIMESTAMP": ts,
                "X-BAPI-RECV-WINDOW": self.recv_window,
                "X-BAPI-SIGN": sign(self.secret, ts + self.key + self.recv_window + payload),
            })
        for attempt in range(4):
            try:
                r = self.s.request(method, url, data=body, headers=headers, timeout=15)
                r.raise_for_status()
                data = r.json()
                break
            except (requests.ConnectionError, requests.Timeout) as e:
                if attempt == 3:
                    raise BybitError(-2, f"мережа недоступна: {e}") from e
                time.sleep(2 ** attempt)
            except requests.HTTPError as e:
                code = e.response.status_code if e.response is not None else 0
                if code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                hint = " (403: доступ з цієї країни/IP заблоковано Bybit)" if code == 403 else ""
                raise BybitError(-3, f"HTTP {code}{hint}") from e
            except ValueError as e:
                raise BybitError(-4, f"некоректна відповідь: {e}") from e
        if data.get("retCode") != 0:
            raise BybitError(data.get("retCode"), data.get("retMsg", ""))
        return data["result"]

    # ---------------------------------------------------------------- market
    def klines(self, symbol: str, interval: str = "D", limit: int = 300) -> pd.DataFrame:
        """Повертає ЛИШЕ закриті свічки, від старої до нової."""
        res = self._request("GET", "/v5/market/kline", {
            "category": "linear", "symbol": symbol, "interval": interval, "limit": limit})
        rows = res["list"]  # від нової до старої; [start, o, h, l, c, volume, turnover]
        df = pd.DataFrame(rows, columns=["start", "open", "high", "low", "close", "volume", "turnover"])
        df["timestamp"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("timestamp").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
        return df.iloc[:-1]  # остання свічка ще формується

    def klines_history(self, symbol: str, interval: str = "60", bars: int = 9000) -> pd.DataFrame:
        """Довга історія закритих свічок: Bybit віддає ≤1000 за запит, тож гортаємо назад через end."""
        parts, end = [], None
        while sum(len(p) for p in parts) < bars:
            q = {"category": "linear", "symbol": symbol, "interval": interval, "limit": 1000}
            if end is not None:
                q["end"] = end
            rows = self._request("GET", "/v5/market/kline", q)["list"]
            if not rows:
                break
            df = pd.DataFrame(rows, columns=["start", "open", "high", "low", "close", "volume", "turnover"])
            parts.append(df)
            end = int(df["start"].astype("int64").min()) - 1
            if len(rows) < 1000:
                break
        df = pd.concat(parts).drop_duplicates("start")
        df["timestamp"] = pd.to_datetime(df["start"].astype("int64"), unit="ms", utc=True)
        df = df.set_index("timestamp").sort_index()[["open", "high", "low", "close", "volume"]].astype(float)
        return df.iloc[:-1].tail(bars)

    def instrument(self, symbol: str) -> dict:
        res = self._request("GET", "/v5/market/instruments-info", {"category": "linear", "symbol": symbol})
        info = res["list"][0]
        return {
            "qty_step": info["lotSizeFilter"]["qtyStep"],
            "min_qty": float(info["lotSizeFilter"]["minOrderQty"]),
            "min_notional": float(info["lotSizeFilter"].get("minNotionalValue") or 5.0),
            "tick": info["priceFilter"]["tickSize"],
        }

    def funding_rate(self, symbol: str) -> float:
        """Поточна ставка фандингу за 8 год (+ — лонги платять шортам)."""
        res = self._request("GET", "/v5/market/tickers", {"category": "linear", "symbol": symbol})
        return float(res["list"][0].get("fundingRate") or 0.0)

    # --------------------------------------------------------------- account
    def equity_usdt(self) -> float:
        res = self._request("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"}, auth=True)
        return float(res["list"][0]["totalEquity"])

    def available_usdt(self) -> float:
        """Доступний баланс (як «Доступно» в застосунку Bybit)."""
        res = self._request("GET", "/v5/account/wallet-balance", {"accountType": "UNIFIED"}, auth=True)
        acc = res["list"][0]
        return float(acc.get("totalAvailableBalance") or acc["totalEquity"])

    def position(self, symbol: str) -> dict:
        """{'side': +1/-1/0, 'size': float, 'stop': float|None, 'entry': float}"""
        res = self._request("GET", "/v5/position/list", {"category": "linear", "symbol": symbol}, auth=True)
        for p in res["list"]:
            size = float(p.get("size") or 0)
            if size > 0:
                sl = float(p["stopLoss"]) if p.get("stopLoss") not in (None, "", "0") else None
                return {"side": 1 if p["side"] == "Buy" else -1, "size": size,
                        "stop": sl, "entry": float(p["avgPrice"])}
        return {"side": 0, "size": 0.0, "stop": None, "entry": 0.0}

    def set_leverage(self, symbol: str, lev: float) -> None:
        try:
            self._request("POST", "/v5/position/set-leverage", {
                "category": "linear", "symbol": symbol,
                "buyLeverage": str(lev), "sellLeverage": str(lev)}, auth=True)
        except BybitError as e:
            if e.code != 110043:  # «плече не змінилось» — не помилка
                raise

    def market_order(self, symbol: str, side: int, qty: float, stop_loss: float | None = None,
                     reduce_only: bool = False) -> dict:
        return self._request("POST", "/v5/order/create", {
            "category": "linear", "symbol": symbol,
            "side": "Buy" if side > 0 else "Sell",
            "orderType": "Market", "qty": str(qty),
            "stopLoss": str(stop_loss) if stop_loss else None,
            # стоп по mark price — не вибиває випадковими «шпильками» last price
            "slTriggerBy": "MarkPrice" if stop_loss else None,
            "reduceOnly": reduce_only, "positionIdx": 0,
        }, auth=True)

    def take_profit(self, symbol: str, pos_side: int, qty: float, price: float) -> str:
        """Часткова фіксація прибутку: лімітний reduce-only ордер (комісія maker).
        Bybit сам скасовує reduce-only ордери, коли позиція закрита. Повертає orderId."""
        res = self._request("POST", "/v5/order/create", {
            "category": "linear", "symbol": symbol,
            "side": "Sell" if pos_side > 0 else "Buy",
            "orderType": "Limit", "qty": str(qty), "price": str(price),
            "timeInForce": "GTC", "reduceOnly": True, "positionIdx": 0,
        }, auth=True)
        return res.get("orderId", "")

    def best_bid_ask(self, symbol: str) -> tuple[float, float]:
        res = self._request("GET", "/v5/market/orderbook", {"category": "linear", "symbol": symbol, "limit": 1})
        return float(res["b"][0][0]), float(res["a"][0][0])

    def order_status(self, symbol: str, order_id: str) -> dict:
        res = self._request("GET", "/v5/order/realtime", {"category": "linear", "symbol": symbol,
                                                          "orderId": order_id}, auth=True)
        return res["list"][0] if res["list"] else {}

    def cancel_order(self, symbol: str, order_id: str) -> None:
        try:
            self._request("POST", "/v5/order/cancel", {"category": "linear", "symbol": symbol,
                                                       "orderId": order_id}, auth=True)
        except BybitError as e:
            if e.code not in (110001, 170213):  # ордер вже виконано / не існує
                raise

    def limit_then_market(self, symbol: str, side: int, qty: float, stop_loss: float | None = None,
                          qty_step: str = "0.001", wait_sec: int = 60, poll_sec: float = 3.0) -> float:
        """Спершу лімітний PostOnly по найкращій ціні своєї сторони (комісія maker 0.02%),
        якщо за wait_sec не виконався повністю — скасувати і добрати залишок ринковим.
        Повертає виконану кількість."""
        bid, ask = self.best_bid_ask(symbol)
        px = bid if side > 0 else ask
        res = self._request("POST", "/v5/order/create", {
            "category": "linear", "symbol": symbol, "side": "Buy" if side > 0 else "Sell",
            "orderType": "Limit", "price": str(px), "qty": str(qty), "timeInForce": "PostOnly",
            "stopLoss": str(stop_loss) if stop_loss else None,
            "slTriggerBy": "MarkPrice" if stop_loss else None, "positionIdx": 0}, auth=True)
        oid = res["orderId"]
        filled = 0.0
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            time.sleep(poll_sec)
            st = self.order_status(symbol, oid)
            filled = float(st.get("cumExecQty") or 0)
            if st.get("orderStatus") in ("Filled", "Cancelled", "Rejected", "Deactivated"):
                break
        self.cancel_order(symbol, oid)
        st = self.order_status(symbol, oid)
        filled = float(st.get("cumExecQty") or filled)
        rest = round_step(qty - filled, qty_step)
        if rest > 0:
            self.market_order(symbol, side, rest, stop_loss=stop_loss)
        return qty

    def set_stop(self, symbol: str, stop_loss: float) -> dict:
        return self._request("POST", "/v5/position/trading-stop", {
            "category": "linear", "symbol": symbol, "stopLoss": str(stop_loss),
            "slTriggerBy": "MarkPrice", "tpslMode": "Full", "positionIdx": 0}, auth=True)

    def position_mode_ok(self, symbol: str) -> bool:
        """Бот працює лише в one-way режимі (positionIdx=0)."""
        res = self._request("GET", "/v5/position/list", {"category": "linear", "symbol": symbol}, auth=True)
        return all(int(p.get("positionIdx", 0)) == 0 for p in res["list"])
