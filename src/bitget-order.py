import ccxt
import os
import yaml

# Bitget Order - Exklusiv für Sub-Konto (Classic Mode)
# Ausführung: python bitget-order-korrektur.py

# 1. Zugangsdaten für das Sub-Konto laden
SECRETS_PATH = os.path.join(os.path.dirname(__file__), "config", ".secrets.yml")
with open(SECRETS_PATH, "r") as f:
    secrets = yaml.safe_load(f)["bitget"]["sub"]

# 2. CCXT Initialisierung (Minimal Setup für Sub-Account)
exchange = ccxt.bitget({
    'apiKey': secrets["api_key"],
    'secret': secrets["secret"],
    'password': secrets["password"],
    'enableRateLimit': True,
    'options': {
        'defaultType': 'swap'  # Zwingend für Perpetual Futures, keine UTA-Hacks nötig!
    }
})

# 3. Order Parameter
symbol_ccxt = "SOL/USDT:USDT"
side = "buy"          # 'buy' oder 'sell'
amount = 1
market_order = True
limit_price = 125.0   # Nur relevant, wenn market_order = False
close_position = False  # True schließt die gesamte offene Position für dieses Symbol

# 4. Order Ausführung
try:
    # Close Position
    if close_position:
        order = exchange.close_position(symbol_ccxt)
        print(f"✅ Position geschlossen: {symbol_ccxt} (ID: {order['id']})")
        
    # Market Order
    elif market_order:
        order = exchange.create_market_order(
            symbol=symbol_ccxt,
            side=side,
            amount=amount
        )
    else:
    # Limit Order
        order = exchange.create_limit_order(
            symbol=symbol_ccxt,
            side=side,
            amount=amount,
            price=limit_price
        )
        
    if not close_position:
        print(f"✅ Order erfolgreich: {side.upper()} {amount} {symbol_ccxt} (ID: {order['id']})")
    
except Exception as e:
    print(f"❌ Fehler bei der Orderausführung: {str(e)}")