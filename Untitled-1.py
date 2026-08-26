#!/usr/bin/env python3
"""
===========================================================================
BLESSED TRADE — PIXEL 9 QUOTEX AUTOMATED TRADING SYSTEM (KIVY GUI EDITION)
===========================================================================
"""

import os
import sys
import time
import json
import csv
import io
import base64
import threading
import subprocess
import traceback
from datetime import datetime, timezone

from PIL import Image

# Kivy GUI Інтерфейс
import kivy
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
try:
    from kivy.uix.scrollview import ScrollView  # type: ignore[import-not-found]
except ImportError:
    # Kivy is optional until the GUI is started; keep headless imports usable.
    ScrollView = None
from kivy.uix.textinput import TextInput
from kivy.clock import Clock

# Опціональні залежності (AI Screen Watcher & Screen Capture)
try:
    import mss
except ImportError:
    mss = None

try:
    import anthropic
except ImportError:
    anthropic = None


# ===========================================================================
# ГРАФІЧНИЙ БАНЕР (ASCII ART)
# ===========================================================================

BANNER = r"""
===========================================================================
  __  _     _    _     _     _      ___ 
 |  )| |   | / _/ _|| |  _ \  |_   _|  _ \  / \  |  _ \| __|
 |  _ \| |   |  _| \_ \_ \|  _| | | | |   | | | |_) |/ _ \ | | | |  _|  
 | |_) | |_| |_ _) |) | |_| |_| |   | | |  _ </ _ \| |_| | |___ 
 |__/|_|_|//|_|/    |_| |_| \_/_/   \_\/|___|
                                                                           
               🎯 PIXEL 9 QUOTEX AUTOMATED TRADING SYSTEM
===========================================================================
"""

# ===========================================================================
# БЛОК 1: НАЛАШТУВАННЯ ТА КООРДИНАТИ ДЛЯ PIXEL 9
# ===========================================================================

DEFAULT_SETTINGS = {
    "symbols": ["EUR/USD (OTC)"],
    "poll_interval_sec": 1,
    "click_cooldown_sec": 10,
    "trade_amount_usdt": 1,
    
    # Робота БЕЗ ROOT (через Wireless ADB)
    "use_root": False,
    "use_adb": True,
    "adb_host": "127.0.0.1",

    # AI Screen Watcher налаштування
    "enable_ai_watcher": False,
    "ai_analyze_interval": 1.5,
    "anthropic_api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
    "ai_model": "claude-sonnet-4-6",
    "ai_prompt": "Коротко опиши тренд (UP/DOWN/SIDEWAYS) та колір свічки.",

    # Координати з Pointer Location для Pixel 9
    "chart_x": 470,
    "chart_y": 320,
    "green_btn_x": 447,
    "green_btn_y": 1980,
    "red_btn_x": 448,
    "red_btn_y": 2171,
    
    "max_trades_per_day": 50,
    "max_daily_loss_usdt": 20,
    "max_open_positions": 1,
    "stop_loss_pct": 2.0,
    "take_profit_pct": 4.0,
}

CONFIG_FILE = os.path.expanduser("~/.blessed_trade_config.json")
LOG_TXT_FILE = os.path.expanduser("~/blessed_trade_events.log")
TRADES_CSV_FILE = os.path.expanduser("~/blessed_trade_trades.csv")

ai_last_result = "Очікую перший аналіз..."
ai_analyzing = False
watcher_running = True
bot_running = False
gui_log_buffer = []


def load_settings():
    settings = dict(DEFAULT_SETTINGS)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                user_cfg = json.load(f)
            settings.update(user_cfg)
        except Exception:
            pass
    return settings


def log_msg(msg):
    now = datetime.now(timezone.utc).strftime("%H:%M:%S")
    line = f"[{now}] {msg}"
    print(line)
    gui_log_buffer.append(line)
    if len(gui_log_buffer) > 100:
        gui_log_buffer.pop(0)
    try:
        with open(LOG_TXT_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass

def log_trade_csv(symbol, timeframe, side, price, amount, reason):
    file_exists = os.path.exists(TRADES_CSV_FILE)
    try:
        with open(TRADES_CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["date_utc", "symbol", "timeframe", "side", "price", "amount", "reason"])
            writer.writerow([
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                symbol, timeframe, side, price, amount, reason,
            ])
    except Exception:
        pass


# ===========================================================================
# БЛОК 2: SCREEN WATCHER (CLAUDE VISION + AI ANALYZER)
# ===========================================================================

def screenshot_to_base64():
    if mss is None:
        return None
    with mss.mss() as sct:
        monitor = sct.monitors[1]
        raw = sct.grab(monitor)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        img.thumbnail((1280, 1280))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()


def analyze_screen_ai(settings):
    global ai_last_result, ai_analyzing
    api_key = settings.get("anthropic_api_key")
    if anthropic is None or not api_key:
        ai_last_result = "Немає anthropic SDK або API ключа."
        return

    ai_analyzing = True
    try:
        client = anthropic.Anthropic(api_key=api_key)
        b64 = screenshot_to_base64()
        if not b64:
            return
        response = client.messages.create(
            model=settings.get("ai_model", "claude-sonnet-4-6"),
            max_tokens=300,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": b64,
                    }},
                    {"type": "text", "text": settings.get("ai_prompt")},
                ],
            }],
        )
        text = "".join(b.text for b in response.content if hasattr(b, "text"))
        ai_last_result = text.strip()
        log_msg(f"[Аналіз екрана AI]: {ai_last_result}")
    except Exception as e:
        ai_last_result = f"Помилка аналізу: {e}"
    finally:
        ai_analyzing = False


def analyze_ai_loop(settings):
    interval = settings.get("ai_analyze_interval", 1.5)
    while watcher_running:
        analyze_screen_ai(settings)
        waited = 0.0
        while watcher_running and waited < interval:
            time.sleep(0.1)
            waited += 0.1


# ===========================================================================
# БЛОК 3: РОБОТА З ЕКРАНОМ ТА ТАПАМИ ЧЕРЕЗ ADB (БЕЗ ROOT)
# ===========================================================================

def get_pixel_color_fast(x, y):
    """Швидкий знімок екрана через ADB без Root-прав"""
    try:
        subprocess.run(
            ["adb", "shell", "screencap", "-p", "/sdcard/screen.png"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        subprocess.run(
            ["adb", "pull", "/sdcard/screen.png", "./screen.png"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        if os.path.exists("screen.png"):
            img = Image.open("screen.png")
            color = img.getpixel((x, y))[:3]
            os.remove("screen.png")
            return color
    except Exception as e:
        log_msg(f"Помилка зчитування екрана ADB: {e}")
    return (0, 0, 0)


def analyze_live_screen_color(chart_x, chart_y):
    """
    Аналізує колір пікселя свічки.
    Повертає КОРТЕЖ з 2 елементів: (STATUS, (R, G, B))
    """
    r, g, b = get_pixel_color_fast(chart_x, chart_y)
    
    # Ігноруємо темно-синє / чорне тло Quotex
    if r < 40 and g < 40 and b < 50:
        return "NEUTRAL", (r, g, b)
        
    # Зелена свічка
    if g > 90 and g > r + 20:
        return "GREEN", (r, g, b)
        
    # Червона свічка
    if r > 90 and r > g + 20:
        return "RED", (r, g, b)
        
    return "NEUTRAL", (r, g, b)


def tap_screen(x, y, settings):
    """Відправляє клік через ADB без Root"""
    if settings.get("use_adb"):
        os.system(f"adb shell input tap {x} {y}")
    elif settings.get("use_root"):
        os.system(f"su -c 'input tap {x} {y}'")
    else:
        os.system(f"input tap {x} {y}")


# ===========================================================================
# БЛОК 4: АНАЛІЗ ПАТЕРНІВ ТА МАТЕМАТИКА СВІЧОК (МОЛОТ / SUPPORT / ATR)
# ===========================================================================

def get_candle_color(candle):
    ts, open_p, high_p, low_p, close_p, vol = candle
    return "GREEN" if close_p >= open_p else "RED"


def is_hammer(candle):
    ts, o, h, l, c, v = candle
    body = abs(c - o)
    full_range = h - l
    if full_range == 0:
        return False
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    if body == 0:
        body = full_range * 0.001
    is_long_lower_wick = lower_wick >= 2 * body
    is_small_upper_wick = upper_wick <= body * 0.5
    is_small_body = body <= full_range * 0.35
    return is_long_lower_wick and is_small_upper_wick and is_small_body


def is_at_support(candle, history, lookback, tolerance_pct):
    if len(history) < lookback:
        return False
    recent = history[-lookback:]
    recent_low = min(c[3] for c in recent)
    current_low = candle[3]
    if recent_low == 0:
        return False
    diff_pct = abs(current_low - recent_low) / recent_low * 100
    return diff_pct <= tolerance_pct


def calc_atr(history, period):
    if len(history) < period + 1:
        return None
    trs = []
    for i in range(1, len(history)):
        h = history[i][2]
        l = history[i][3]
        prev_close = history[i - 1][4]
        tr = max(h - l, abs(h - prev_close), abs(l - prev_close))
        trs.append(tr)
    return sum(trs[-period:]) / period


# ===========================================================================
# БЛОК 5: КЕРУВАННЯ РИЗИКОМ (RISK MANAGER & CIRCUIT BREAKER)
# ===========================================================================

class RiskManager:
    """Відстежує відкриті позиції та денні ліміти."""

    def __init__(self, settings):
        self.settings = settings
        self.positions = {}
        self.trades_today = 0
        self.pnl_today = 0.0
        self.day = datetime.now(timezone.utc).date()

    def _reset_if_new_day(self):
        today = datetime.now(timezone.utc).date()
        if today != self.day:
            self.day = today
            self.trades_today = 0
            self.pnl_today = 0.0
            log_msg("🔄 Новий торговий день — лічильники скинуто.")

    def circuit_breaker_tripped(self):
        self._reset_if_new_day()
        if self.trades_today >= self.settings["max_trades_per_day"]:
            return f"досягнуто max_trades_per_day ({self.settings['max_trades_per_day']})"
        if self.pnl_today <= -abs(self.settings["max_daily_loss_usdt"]):
            return f"досягнуто max_daily_loss_usdt ({self.settings['max_daily_loss_usdt']})"
        return None

    def can_open_new_position(self, symbol):
        if symbol in self.positions:
            return False
        return len(self.positions) < self.settings["max_open_positions"]

    def register_entry(self, symbol, price, amount):
        self.positions[symbol] = {"entry_price": price, "amount": amount}
        self.trades_today += 1

    def register_exit(self, symbol, exit_price):
        pos = self.positions.pop(symbol, None)
        if pos:
            pnl = (exit_price - pos["entry_price"]) * pos["amount"]
            self.pnl_today += pnl
            self.trades_today += 1
            return pnl
        return 0.0

    def check_stop_take(self, symbol, current_price):
        pos = self.positions.get(symbol)
        if not pos:
            return None
        entry = pos["entry_price"]
        change_pct = (current_price - entry) / entry * 100
        if change_pct <= -abs(self.settings["stop_loss_pct"]):
            return "SL"
        if change_pct >= self.settings["take_profit_pct"]:
            return "TP"
        return None


# ===========================================================================
# БЛОК 6: ГОЛОВНИЙ ЦИКЛ ТРЕЙДИНГУ
# ===========================================================================

def bot_trading_loop(settings):
    global bot_running
    log_msg("🚀 Трейдинг-бот запущено у фоновому режимі!")
    risk_mgr = RiskManager(settings)
    last_click_time = 0

    while bot_running:
        try:
            breaker = risk_mgr.circuit_breaker_tripped()
            if breaker:
                log_msg(f"⛔ Бот зупинено лімітом ризику: {breaker}")
                bot_running = False
                break

            chart_x = settings["chart_x"]
            chart_y = settings["chart_y"]
            status, color = analyze_live_screen_color(chart_x, chart_y)

            now = time.time()
            cooldown = settings.get("click_cooldown_sec", 10)

            if now - last_click_time >= cooldown:
                if status == "GREEN":
                    log_msg(f"🟢 Сигнал ВГОРА! Колір пікселя: {color}. Натискаю зелену кнопку...")
                    tap_screen(settings["green_btn_x"], settings["green_btn_y"], settings)
                    log_trade_csv(settings["symbols"][0], "1m", "UP", 0.0, settings["trade_amount_usdt"], "Green candle pixel")
                    risk_mgr.register_entry(settings["symbols"][0], 0.0, settings["trade_amount_usdt"])
                    last_click_time = now

                elif status == "RED":
                    log_msg(f"🔴 Сигнал ВНИЗ! Колір пікселя: {color}. Натискаю червону кнопку...")
                    tap_screen(settings["red_btn_x"], settings["red_btn_y"], settings)
                    log_trade_csv(settings["symbols"][0], "1m", "DOWN", 0.0, settings["trade_amount_usdt"], "Red candle pixel")
                    risk_mgr.register_entry(settings["symbols"][0], 0.0, settings["trade_amount_usdt"])
                    last_click_time = now

            time.sleep(settings.get("poll_interval_sec", 1))

        except Exception as e:
            log_msg(f"Помилка в циклі: {e}")
            time.sleep(2)

    log_msg("🛑 Трейдинг-бот зупинено.")


# ===========================================================================
# БЛОК 7: KIVY GRAPHICAL INTERFACE (GUI)
# ===========================================================================

class MainUI(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = 'vertical'
        self.padding = 15
        self.spacing = 10

        self.settings = load_settings()

        # ASCII Банер в лог при запуску
        for line in BANNER.split('\n'):
            if line.strip():
                log_msg(line)

        # Заголовок додатка
        self.add_widget(Label(
            text="🎯 BLESSED TRADE — PIXEL 9", 
            font_size='22sp', 
            size_hint_y=None, 
            height=40,
            bold=True
        ))

        # Статус системи
        self.status_label = Label(
            text="Статус: ГОТОВИЙ ДО ЗАКЛЮЧЕННЯ УГОД", 
            font_size='15sp', 
            size_hint_y=None, 
            height=30
        )
        self.add_widget(self.status_label)

        # Панель кнопок Керування
        btn_layout = GridLayout(cols=2, spacing=10, size_hint_y=None, height=60)
        
        self.btn_start = Button(text="ЗАПУСТИТИ", background_color=(0, 0.8, 0.2, 1), bold=True)
        self.btn_start.bind(on_press=self.start_bot)
        btn_layout.add_widget(self.btn_start)

        self.btn_stop = Button(text="ЗУПИНИТИ", background_color=(0.9, 0.1, 0.1, 1), bold=True)
        self.btn_stop.bind(on_press=self.stop_bot)
        btn_layout.add_widget(self.btn_stop)

        self.add_widget(btn_layout)

        # Консоль виводу логів в реальному часі
        self.add_widget(Label(text="Консоль подій та сигналів:", size_hint_y=None, height=20, halign='left'))
        self.log_input = TextInput(readonly=True, multiline=True, font_size='11sp')
        self.add_widget(self.log_input)

    def start_bot(self, instance):
        global bot_running
        bot_running = True
        self.status_label.text = "Статус: БОТ АКТИВНИЙ 🟢"
        log_msg("✅ Бот запущено!")
        
        # Запуск торгівельного циклу в окремому потоку
        trading_thread = threading.Thread(target=bot_trading_loop, args=(self.settings,), daemon=True)
        trading_thread.start()

    def stop_bot(self, instance):
        global bot_running
        bot_running = False
        self.status_label.text = "Статус: БОТ ЗУПИНЕН 🛑"
        log_msg("❌ Бот зупинено!")

    def update_log_display(self, dt):
        """Оновлює дисплей логу кожні 0.5 сек"""
        self.log_input.text = "\n".join(gui_log_buffer)
        self.log_input.cursor = (0, len(gui_log_buffer))


class BlessedTradeApp(App):
    def build(self):
        self.title = "🎯 BLESSED TRADE — PIXEL 9 QUOTEX BOT"
        main_ui = MainUI()
        
        # Оновлюємо логи кожні 0.5 сек
        Clock.schedule_interval(main_ui.update_log_display, 0.5)
        
        return main_ui


if __name__ == '__main__':
    BlessedTradeApp().run()
