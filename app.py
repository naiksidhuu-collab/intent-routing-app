from flask import Flask, jsonify, render_template, request
from predictor import MAX_CHARS, Router

app = Flask(__name__)
_router = None
OOS_REPLY = "Sorry, I can't help with that here. I'll pass you to a human agent."


def router():
    global _router
    _router = _router or Router()
    return _router


@app.get("/")
def index():
    return render_template("index.html", max_chars=MAX_CHARS)


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/api/route")
def route():
    data = request.get_json(silent=True)
    text = data.get("text") if isinstance(data, dict) else None
    if not isinstance(text, str) or not text.strip():
        return jsonify(error="Type a customer-support message first."), 400
    if len(text) > MAX_CHARS:
        return jsonify(error=f"Message is too long (max {MAX_CHARS} characters)."), 400
    out = router().route(text.strip())
    out["reply"] = f"Routing to the '{out['intent']}' handler." if out["routed"] else OOS_REPLY
    return jsonify(out)


if __name__ == "__main__":
    router()                       # load once at start-up
    app.run(host="0.0.0.0", port=5000)
