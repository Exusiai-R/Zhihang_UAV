#!/usr/bin/env python3
"""Local-only HTTP server for reviewing and correcting detection labels."""

import argparse
import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from zhihang_perception_dataset import MODEL_CLASSES
from zhihang_perception_dataset.review_store import REVIEW_STATUSES, ReviewError, ReviewStore


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "ZhihangReview/1.0"

    @property
    def app(self):
        return self.server.app

    def log_message(self, fmt, *args):
        print("[review] " + fmt % args)

    def json_response(self, value, status=HTTPStatus.OK):
        payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def error_response(self, status, message):
        self.json_response({"error": str(message)}, status)

    def serve_file(self, path):
        try:
            size = path.stat().st_size
            mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with path.open("rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except FileNotFoundError:
            self.error_response(HTTPStatus.NOT_FOUND, "file not found")

    def do_GET(self):
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                return self.serve_file(self.app.web_root / "review.html")
            if parsed.path == "/api/config":
                items = [self.app.store.materialize(key) for key in self.app.store.items]
                sources = sorted({item.get("source", "") for item in items})
                reasons = sorted({reason for item in items for reason in item.get("reasons", [])})
                counts = {status: sum(item["status"] == status for item in items)
                          for status in REVIEW_STATUSES}
                return self.json_response({
                    "class_names": list(MODEL_CLASSES),
                    "statuses": list(REVIEW_STATUSES),
                    "sources": sources,
                    "reasons": reasons,
                    "counts": counts,
                    "total": len(items),
                })
            if parsed.path == "/api/items":
                class_value = params.get("class_id", [""])[0]
                class_id = int(class_value) if class_value != "" else None
                values = self.app.store.list_items(
                    source=params.get("source", [""])[0],
                    status=params.get("status", [""])[0],
                    reason=params.get("reason", [""])[0],
                    class_id=class_id,
                    query=params.get("q", [""])[0],
                )
                offset = max(0, int(params.get("offset", ["0"])[0]))
                limit = min(20000, max(1, int(params.get("limit", ["100"])[0])))
                compact = [{
                    "item_id": item["item_id"],
                    "sample_id": item.get("sample_id"),
                    "source": item.get("source"),
                    "status": item["status"],
                    "reasons": item.get("reasons", []),
                    "box_count": len(item.get("current_boxes", [])),
                } for item in values[offset:offset + limit]]
                return self.json_response({
                    "items": compact,
                    "total": len(values),
                    "offset": offset,
                    "limit": limit,
                })
            if parsed.path == "/api/item":
                item_id = params.get("id", [""])[0]
                return self.json_response(self.app.store.materialize(item_id))
            if parsed.path.startswith("/media/"):
                relative = Path(unquote(parsed.path[len("/media/"):]))
                target = (self.app.workspace / relative).resolve()
                if self.app.workspace != target and self.app.workspace not in target.parents:
                    return self.error_response(HTTPStatus.FORBIDDEN, "invalid media path")
                return self.serve_file(target)
            return self.error_response(HTTPStatus.NOT_FOUND, "unknown endpoint")
        except (ReviewError, ValueError) as exc:
            return self.error_response(HTTPStatus.BAD_REQUEST, exc)
        except Exception as exc:
            return self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, exc)

    def read_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ReviewError("invalid Content-Length")
        if length <= 0 or length > 4 * 1024 * 1024:
            raise ReviewError("request body length is invalid")
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ReviewError("request body is invalid JSON: {}".format(exc))
        if not isinstance(value, dict):
            raise ReviewError("request body must be an object")
        return value

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            payload = self.read_body()
            if parsed.path == "/api/decision":
                return self.json_response({"decision": self.app.store.save(payload)})
            if parsed.path == "/api/undo":
                item_id = str(payload.get("item_id", ""))
                return self.json_response({"decision": self.app.store.undo(item_id)})
            if parsed.path == "/api/export":
                return self.json_response({"report": self.app.store.export()})
            return self.error_response(HTTPStatus.NOT_FOUND, "unknown endpoint")
        except (ReviewError, ValueError) as exc:
            return self.error_response(HTTPStatus.BAD_REQUEST, exc)
        except Exception as exc:
            return self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, exc)


class ReviewApplication:
    def __init__(self, workspace, web_root):
        self.workspace = workspace.resolve()
        self.web_root = web_root.resolve()
        self.store = ReviewStore(self.workspace, MODEL_CLASSES)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--web-root", type=Path)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("review server may only bind to localhost")
    workspace = args.workspace.expanduser().resolve()
    if not workspace.is_dir():
        raise SystemExit("workspace does not exist: {}".format(workspace))
    default_web = Path(__file__).resolve().parent.parent / "web"
    web_root = (args.web_root or default_web).expanduser().resolve()
    if not (web_root / "review.html").is_file():
        raise SystemExit("review web assets are missing: {}".format(web_root))
    application = ReviewApplication(workspace, web_root)
    server = ThreadingHTTPServer((args.host, args.port), ReviewHandler)
    server.app = application
    print("Zhihang dataset review: http://{}:{}/".format(args.host, args.port))
    print("workspace={}".format(workspace))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
