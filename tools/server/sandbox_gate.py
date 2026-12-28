#!/usr/bin/env python3
"""Gate outside the cage: forwards only edit requests from the cage Unix socket to the GrayLLAMA live-weights endpoint."""
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request


def log(path, obj):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except OSError:
        pass


def main():
    if len(sys.argv) < 5:
        print("sandbox_gate: usage: gate.py SOCKET TOKEN SERVER_URL LOG_PATH", file=sys.stderr)
        return 2
    sock_path, token, server_url, log_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    model_name = sys.argv[5] if len(sys.argv) > 5 else ""
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    os.chmod(sock_path, 0o666)
    srv.listen(16)
    base = server_url.rstrip("/")
    while True:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        try:
            conn.settimeout(120)
            buf = b""
            req = None
            while len(buf) < (1 << 20):
                try:
                    candidate = json.loads(buf.decode("utf-8")) if buf.strip() else None
                except (ValueError, UnicodeDecodeError):
                    candidate = None
                if isinstance(candidate, dict):
                    req = candidate
                    break
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buf += chunk
            if req is None:
                try:
                    req = json.loads(buf.decode("utf-8")) if buf.strip() else {}
                except (ValueError, UnicodeDecodeError):
                    req = None
            if not isinstance(req, dict) or req.get("action") != "edit" or not isinstance(req.get("edits"), list):
                resp = {"ok": False, "error": "gate refused: the cage may only send {\"action\":\"edit\",\"edits\":[...]}", "gate": "cage"}
                log(log_path, {"t": time.time(), "refused": "gate request", "request": str(req)[:400]})
                conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                continue
            edits = req.get("edits")
            if len(edits) == 0 or len(edits) > 16:
                resp = {"ok": False, "error": "gate refused: edits must contain 1 to 16 edits", "gate": "cage"}
                log(log_path, {"t": time.time(), "refused": "edit count", "count": len(edits)})
                conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
                continue
            body = {"action": "sandbox_gate_edit", "token": token, "edits": edits}
            if model_name:
                body["model"] = model_name
            log(log_path, {"t": time.time(), "forward": "sandbox_gate_edit", "edits": edits})
            http_req = urllib.request.Request(base + "/live-weights/action", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            status = 0
            try:
                with urllib.request.urlopen(http_req, timeout=120) as r:
                    status = r.status
                    data = json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                status = e.code
                try:
                    data = json.loads(e.read().decode("utf-8"))
                except Exception:
                    data = {"ok": False, "error": str(e)}
            except Exception as e:
                status = 500
                data = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            log(log_path, {"t": time.time(), "result": status, "ok": bool(data.get("ok")) if isinstance(data, dict) else False})
            conn.sendall((json.dumps({"http_status": status, "response": data}, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception as e:
            try:
                conn.sendall((json.dumps({"ok": False, "error": f"gate error: {type(e).__name__}: {e}"}, ensure_ascii=False) + "\n").encode("utf-8"))
            except Exception:
                pass
        finally:
            try:
                conn.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
