# config for the whole proxy
# everything reads from env vars
# and if u have a .env file we load that too
# pretty simple nothing fancy here

import os
import logging

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEBUG         = os.getenv("DEBUG", "0") == "1"
BEARER_TOKEN  = os.getenv("DEEPSEEK_BEARER_TOKEN", "")
PROXY_API_KEY = os.getenv("PROXY_API_KEY", "sk-proxy-secret")
PORT          = int(os.getenv("PORT", "3000"))

DEEPSEEK_BASE = "https://chat.deepseek.com"
WASM_PATH     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sha3_wasm_bg.wasm")
WASM_URL      = "https://fe-static.deepseek.com/chat/static/sha3_wasm_bg.7b9ca65ddd.wasm"

# logging setup
# if debug is on we go verbose
# otherwise just normal info level
# full chill only
logging.basicConfig(
    level=logging.DEBUG if DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("deepseek-proxy")