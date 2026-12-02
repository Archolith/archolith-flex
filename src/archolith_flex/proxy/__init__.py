"""OpenAI Responses API proxy that sends every call on Flex under a persistent spend cap.

For any OpenAI Responses API client whose own provider can run out.
Run it with `python -m archolith_flex.proxy`; see `.agent/architecture.md`.
"""
from .errors import ProxyError
from .gateway import Gateway
from .responses import LUNA_RATES, ProxyConfig, normalize
from .server import make_handler, serve

__all__ = ["Gateway", "LUNA_RATES", "ProxyConfig", "ProxyError", "make_handler", "normalize", "serve"]
