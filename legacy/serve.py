"""Serve the site locally with caching disabled: python3 scripts/serve.py [port]

If the port is taken, the next free one is used instead.
"""
import http.server
import os
import sys

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 5173
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class NoCache(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=ROOT, **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


for port in range(PORT, PORT + 20):
    try:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), NoCache)
        break
    except OSError:
        print(f"Port {port} is in use, trying {port + 1}…")
else:
    sys.exit(f"No free port between {PORT} and {PORT + 19}.")

print(f"Serving on http://localhost:{port}  (Ctrl+C to stop)")
try:
    server.serve_forever()
except KeyboardInterrupt:
    print("\nStopped.")
