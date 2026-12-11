#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")/Tarea02/web"
exec python3 - <<'PY'
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

try:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), SimpleHTTPRequestHandler)
except OSError as error:
    import errno
    if error.errno != errno.EADDRINUSE:
        raise
    server = ThreadingHTTPServer(("127.0.0.1", 0), SimpleHTTPRequestHandler)
with server:
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"EcoSort: {url}  (Ctrl+C para cerrar)", flush=True)
    webbrowser.open_new_tab(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
PY
