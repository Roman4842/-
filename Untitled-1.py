#!/usr/bin/env python3
"""
===========================================================================
BLESSED TRADE — PIXEL 9 QUOTEX AUTOMATED TRADING SYSTEM (NATIVE ANDROID)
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
import traceback
from datetime import datetime, timezone

# Для обробки зображень
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Kivy GUI Інтерфейс
import kivy
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.gridlayout import GridLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.textinput import TextInput
from kivy.clock import Clock
from kivy.core.window import Window

Window.size = (1080, 1920)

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
                                                                           
    🎯 BLESSED TRADE — PIXEL 9 (БЕЗ ADB - НАТИВНИЙ ANDROID)
===========================================================================
"""

# ===========================================================================
# БЛОК 1: НАЛАШТУВАННЯ ТА КООРДИНАТИ
# ===========================================================================

DEFAULT_SETTINGS = {
    "symbols": ["EUR/USD (OTC)"],
    "poll_interval_sec": 1,
    "click_cooldown_sec": 10,
    "trade_amount_usdt": 1,
    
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

ai_last_result = "Готовий до роботи..."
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
    except Exception as e:
        log_msg(f"Помилка запису CSV: {e}")


# ===========================================================================
# БЛОК 2: ДОТИК ТА НАТИСКАННЯ БЕЗ ADB (SHELL КОМАНДИ)
# ===========================================================================

def tap_screen_shell(x, y):
    """Натиснення екрана через shell 'input tap' команду"""
    try:
        os.system(f"input tap {x} {y}")
        log_msg(f"✅ Дотик: ({x}, {y})")
        return True
    except Exception as e:
        log_msg(f"❌ Помилка дотику: {e}")
        return False


def tap_screen(x, y, settings=None):
    """Натиснення екрана - просто використовує shell команду"""
    tap_screen_shell(x, y)


# ===========================================================================
# БЛОК 3: ЗНІМОК ЕКРАНА БЕЗ ADB (SCREENCAP)
# ===========================================================================

def get_pixel_color_native(x, y):
    """Отримати колір пікселя без ADB - прямо на телефоні"""
    try:
        if not PIL_AVAILABLE:
            log_msg("⚠️ PIL недоступна для анализу кольорів")
            return (0, 0, 0)
        
        # Використовуємо screencap прямо на Android
        os.system("screencap -p /sdcard/DCIM/temp_screen.png")
        time.sleep(0.2)
        
        if os.path.exists("/sdcard/DCIM/temp_screen.png"):
            img = Image.open("/sdcard/DCIM/temp_screen.png")
            color = img.getpixel((x, y))[:3]
            os.remove("/sdcard/DCIM/temp_screen.png")
            return color
        
        return (0, 0, 0)
    except Exception as e:
        log_msg(f"⚠️ Помилка зчитування пікселя: {e}")
        return (0, 0, 0)


def analyze_live_screen_color(chart_x, chart_y):
    """
    Аналізує колір пікселя свічки.
    Повертає КОРТЕЖ: (STATUS, (R, G, B))
    """
    r, g, b = get_pixel_color_native(chart_x, chart_y)
    
    log_msg(f"📊 Пікселі: R={r}, G={g}, B={b}")
    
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


# ===========================================================================
# БЛОК 4: КЕРУВАННЯ РИЗИКОМ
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


# ===========================================================================
# БЛОК 5: ГОЛОВНИЙ ЦИКЛ ТРЕЙДИНГУ
# ===========================================================================

def bot_trading_loop(settings):
    global bot_running
    log_msg("🚀 Трейдинг-бот запущено БЕЗ ADB!")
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
                    log_msg(f"🟢 Сигнал ВГОРА! Натискаю зелену кнопку...")
                    tap_screen(settings["green_btn_x"], settings["green_btn_y"])
                    log_trade_csv(settings["symbols"][0], "1m", "UP", 0.0, settings["trade_amount_usdt"], "Green candle")
                    risk_mgr.register_entry(settings["symbols"][0], 0.0, settings["trade_amount_usdt"])
                    last_click_time = now

                elif status == "RED":
                    log_msg(f"🔴 Сигнал ВНИЗ! Натискаю червону кнопку...")
                    tap_screen(settings["red_btn_x"], settings["red_btn_y"])
                    log_trade_csv(settings["symbols"][0], "1m", "DOWN", 0.0, settings["trade_amount_usdt"], "Red candle")
                    risk_mgr.register_entry(settings["symbols"][0], 0.0, settings["trade_amount_usdt"])
                    last_click_time = now

            time.sleep(settings.get("poll_interval_sec", 1))

        except Exception as e:
            log_msg(f"❌ Помилка в циклі: {e}")
            traceback.print_exc()
            time.sleep(2)

    log_msg("🛑 Трейдинг-бот зупинено.")


# ===========================================================================
# БЛОК 6: KIVY GUI
# ===========================================================================

class MainUI(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = 'vertical'
        self.padding = 15
        self.spacing = 10

        self.settings = load_settings()

        # ASCII Банер
        for line in BANNER.split('\n'):
            if line.strip():
                log_msg(line)

        # Заголовок
        self.add_widget(Label(
            text="🎯 BLESSED TRADE — БЕЗ ADB", 
            font_size='22sp', 
            size_hint_y=None, 
            height=40,
            bold=True
        ))

        # Статус
        self.status_label = Label(
            text="Статус: ГОТОВИЙ", 
            font_size='15sp', 
            size_hint_y=None, 
            height=30
        )
        self.add_widget(self.status_label)

        # Кнопки
        btn_layout = GridLayout(cols=2, spacing=10, size_hint_y=None, height=60)
        
        self.btn_start = Button(text="ЗАПУСТИТИ", background_color=(0, 0.8, 0.2, 1), bold=True)
        self.btn_start.bind(on_press=self.start_bot)
        btn_layout.add_widget(self.btn_start)

        self.btn_stop = Button(text="ЗУПИНИТИ", background_color=(0.9, 0.1, 0.1, 1), bold=True)
        self.btn_stop.bind(on_press=self.stop_bot)
        btn_layout.add_widget(self.btn_stop)

        self.add_widget(btn_layout)

        # Тестова кнопка
        self.btn_test = Button(text="🧪 ТЕСТ ДОТИКУ", background_color=(0.2, 0.2, 0.9, 1), bold=True, size_hint_y=None, height=50)
        self.btn_test.bind(on_press=self.test_tap)
        self.add_widget(self.btn_test)

        # Консоль логів
        self.add_widget(Label(text="Логи:", size_hint_y=None, height=20))
        self.log_input = TextInput(readonly=True, multiline=True, font_size='11sp')
        self.add_widget(self.log_input)

        # Таймер оновлення
        Clock.schedule_interval(self.update_log_display, 0.5)

    def start_bot(self, instance):
        global bot_running
        if not bot_running:
            bot_running = True
            self.status_label.text = "Статус: БОТ АКТИВНИЙ 🟢"
            log_msg("✅ Бот запущено!")
            
            threading.Thread(target=bot_trading_loop, args=(self.settings,), daemon=True).start()

    def stop_bot(self, instance):
        global bot_running
        bot_running = False
        self.status_label.text = "Статус: ЗУПИНЕНО 🛑"
        log_msg("❌ Бот зупинено!")

    def test_tap(self, instance):
        """Тестове натискання"""
        log_msg("🧪 Тест: натискаю зелену кнопку...")
        tap_screen(self.settings["green_btn_x"], self.settings["green_btn_y"])

    def update_log_display(self, dt):
        self.log_input.text = "\n".join(gui_log_buffer)


class BlessedTradeApp(App):
    def build(self):
        self.title = "🎯 BLESSED TRADE — БЕЗ ADB"
        return MainUI()


if __name__ == '__main__':
    log_msg("📱 Запуск на Pixel 9 БЕЗ ADB...")
    log_msg(f"PIL доступна: {PIL_AVAILABLE}")
    
    BlessedTradeApp().run()
