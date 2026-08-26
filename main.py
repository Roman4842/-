#!/usr/bin/env python3
"""
Main entry point for Blessed Trade Android App
"""

import os
import sys

# Додаємо поточну папку у path
sys.path.insert(0, os.path.dirname(__file__))

# Імпортуємо та запускаємо додаток
from Untitled_1 import BlessedTradeApp

if __name__ == '__main__':
    app = BlessedTradeApp()
    app.run()
