"""Browser front end for tic_tac_toe.play().

The game keeps running in this process; the page only shows state and sends answers.
Nothing beyond the Python standard library is needed. The server listens on 127.0.0.1 only.
"""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import re
import threading
import time
import webbrowser

PAGE = Path(__file__).resolve().parent / "game_ui.html"

MOVE_LABELS = {
    "getMarker": "Picking up the marker",
    "drawBoard": "Drawing the board",
    "markerDown": "Putting the marker away",
    "pickupEraser": "Picking up the eraser",
    "eraseBoard": "Erasing the board",
    "eraserDown": "Putting the eraser away",
}


def move_label(name):
    match = re.fullmatch(r"draw([xo])(\d\d)", name)
    if match:
        return f"Drawing {match[1].upper()} in {match[2]}"
    return MOVE_LABELS.get(name, name)


def prompt_controls(text):
    """Turn a terminal prompt into buttons so the person rarely needs to type."""
    lower = text.lower()
    buttons, cells = [], False
    if "(yes/no)" in lower:
        buttons = [{"label": "Yes", "value": "yes", "style": "primary"}, {"label": "No", "value": "no"}]
    elif "(x/o)" in lower:
        buttons = [{"label": "X", "value": "x", "style": "mark"}, {"label": "O", "value": "o", "style": "mark"}]
    elif "where did you draw" in lower:
        cells = True
        buttons = [{"label": "End round", "value": "done"}]
    elif "type the box" in lower:
        cells = True
        buttons = [{"label": "Take a new photo", "value": ""}]
    elif "press enter" in lower:
        label = "Take photo" if "photograph" in lower else "Retake" if "retake" in lower else "Continue"
        buttons = [{"label": label, "value": "", "style": "primary"}]
        if "'go'" in lower:
            buttons.append({"label": "Use it anyway", "value": "go"})
        if "'done'" in lower:
            buttons.append({"label": "End round", "value": "done"})
        if "quit" in lower:
            buttons.append({"label": "Quit", "value": "quit"})
    return {"buttons": buttons, "cells": cells}


class Bridge:
    """Shared state between the game thread and the web page."""

    def __init__(self):
        self.lock = threading.Lock()
        self.answers = queue.Queue()
        self.prompt_id = 0
        self.state = {
            "version": 0, "log": [], "board": [""] * 9, "last": None, "human": None, "robot": None,
            "prompt": None, "arm": None, "result": None, "score": {"you": 0, "robot": 0, "draw": 0},
            "erasing": False, "finished": False, "error": None,
        }

    def update(self, **changes):
        with self.lock:
            self.state.update(changes)
            self.state["version"] += 1

    def say(self, text, who="robot"):
        print(text, flush=True)
        with self.lock:
            log = self.state["log"]
            log.append({"who": who, "text": text})
            del log[:-300]
            self.state["version"] += 1

    # --- hooks handed to play() ---

    def write(self, text):
        self.say(str(text))

    def read(self, text):
        with self.lock:
            self.prompt_id += 1
            prompt_id = self.prompt_id
        self.update(prompt={"id": prompt_id, "text": text.strip(), **prompt_controls(text)})
        print(text, end="", flush=True)
        while True:
            try:
                answer_id, answer = self.answers.get(timeout=0.25)  # timeout keeps Ctrl-C working
            except queue.Empty:
                continue
            if answer_id == prompt_id:
                break
        print(answer, flush=True)
        self.update(prompt=None)
        if answer:
            self.say(answer, who="you")
        return answer

    def notify(self, event, **data):
        if event == "round":
            self.update(human=data["human"], robot=data["robot"], result=None, last=None, erasing=False)
        elif event == "board":
            self.update(board=data["board"], last=data.get("last"))
        elif event == "result":
            with self.lock:
                score = dict(self.state["score"])
            result = data["result"]
            if result == "draw":
                score["draw"] += 1
            elif result in ("X", "O"):
                score["robot" if result == data["robot"] else "you"] += 1
            self.update(result=result, score=score)
        elif event == "erased":
            self.update(board=[""] * 9, last=None, result=None, erasing=False)

    def answer(self, prompt_id, text):
        with self.lock:
            current = self.state["prompt"]
        if not current or current["id"] != prompt_id:
            return False
        self.answers.put((prompt_id, text))
        return True

    def snapshot(self):
        with self.lock:
            return json.dumps(self.state)


class ArmView:
    """Wraps the real arm so the page can show which movement is running."""

    def __init__(self, arm, bridge):
        self.arm, self.bridge = arm, bridge

    def validate(self, names=()):
        self.bridge.update(arm={"name": "validate", "label": "Checking saved movements", "running": True})
        try:
            self.arm.validate(names)
        finally:
            self.bridge.update(arm=None)

    def run(self, name):
        self.bridge.update(arm={"name": name, "label": move_label(name), "running": True},
                           erasing=name == "eraseBoard")
        try:
            self.arm.run(name)
        finally:
            self.bridge.update(arm=None)

    def __getattr__(self, name):
        return getattr(self.arm, name)


def make_handler(bridge):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, PAGE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/state"):
                self.send(200, bridge.snapshot(), "application/json")
            else:
                self.send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path != "/answer":
                return self.send(404, "not found", "text/plain")
            try:
                length = min(int(self.headers.get("Content-Length", 0)), 4096)
                body = json.loads(self.rfile.read(length) or b"{}")
                ok = bridge.answer(int(body["id"]), str(body.get("text", ""))[:200])
            except (ValueError, KeyError, TypeError):
                return self.send(400, '{"ok": false}', "application/json")
            self.send(200, json.dumps({"ok": ok}), "application/json")

        def log_message(self, *args):
            pass  # keep the terminal for game messages

    return Handler


def run_ui(game, arm, port=8765, open_browser=True):
    """Run `game(read, write, notify, arm)` while serving the page at http://127.0.0.1:port."""
    bridge = Bridge()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(bridge))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    print(f"Game UI running at {url} (Ctrl-C here stops the game)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        game(bridge.read, bridge.write, bridge.notify, ArmView(arm, bridge))
        bridge.update(finished=True, prompt=None)
    except BaseException as error:
        bridge.update(error=str(error) or type(error).__name__, prompt=None, arm=None)
        raise
    finally:
        time.sleep(1.5)  # let the page pick up the final state
        server.shutdown()
        server.server_close()
