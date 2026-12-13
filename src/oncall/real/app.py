"""Application code of the service. Its lines appear in real stack traces, so this
file must read like ordinary product code: no comments, no environment terms."""


class OrderHandler:
    def handle(self, request: dict) -> dict:
        items = request.get("cart", {}).get("items", [])
        return {"ok": True, "items": len(items)}


class OrderHandlerFast:
    def handle(self, request: dict) -> dict:
        total = request["cart"]["total"]
        return {"ok": True, "total": total}


def load_handler(build_flag: str | None):
    return OrderHandlerFast() if build_flag == "null_field" else OrderHandler()
