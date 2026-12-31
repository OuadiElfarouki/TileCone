"""TileCone with a program in it, as one HTML page, and the places that show one."""

import html
import json
import secrets
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

#: The whole app, compressed. `npm run build:viewer` in the repository writes it.
VIEWER = Path(__file__).parent / "dist" / "viewer.html"
_PLACE = "__TILECONE_PROGRAM__"
#: Seconds a browser has to ask for the page.
_WAIT = 30


def page(program) -> str:
    """The app with this program open. It holds the DSL, the names of submodules and which
    operations are theirs, and nothing else of the call."""
    if not VIEWER.exists():
        raise RuntimeError("this copy of tilecone was installed without its viewer. In the TileCone repository, run "
                           "`npm install` and `npm run build:viewer`. Saving a .tc file works without it")
    before, place, after = VIEWER.read_text(encoding="utf-8").partition(_PLACE)
    if not place:
        raise RuntimeError(f"{VIEWER} has no place for a program")
    # No `<`, so that nothing in the DSL can end the script element that holds it.
    content = {"dsl": program.dsl, "groups": [{"name": g.name, "operations": g.operations} for g in program.groups]}
    return before + json.dumps(content).replace("<", "\\u003c") + after


def in_notebook() -> bool:
    """Whether output goes to a notebook. IPython in a terminal has no kernel."""
    running = getattr(sys.modules.get("IPython"), "get_ipython", lambda: None)()
    return hasattr(running, "kernel")


def show_in_cell(program, height: int) -> None:
    from IPython.display import display

    # Sandboxed without its own origin, the frame can reach neither the notebook nor its storage.
    frame = (f'<iframe sandbox="allow-scripts allow-downloads" allow="clipboard-write" title="TileCone" '
             f'style="width: 100%; height: {int(height)}px; border: 0" srcdoc="{html.escape(page(program))}"></iframe>')
    # As plain data. `HTML(...)` warns about an iframe and suggests one that needs an address.
    display({"text/html": frame, "text/plain": "TileCone. This output needs a notebook that shows HTML."}, raw=True)


def show_in_browser(program) -> None:
    """Serve the page once to the default browser. A file would be simpler, but browsers
    installed as snaps may not read one in a temporary folder."""
    content, sent = page(program).encode("utf-8"), threading.Event()
    # Other users of this machine can reach the port, but not guess the address.
    address = f"/{secrets.token_urlsafe(16)}"

    class Handler(BaseHTTPRequestHandler):
        timeout = _WAIT  # For a connection that asks nothing, which would keep its thread.

        def do_GET(self):
            if self.path != address:
                return self.send_error(404)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
            except OSError:  # The browser dropped this request, and may ask again.
                return
            sent.set()

        def log_message(self, *_):
            pass

    # In threads, since a browser may open a connection it does not use.
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            if not webbrowser.open(f"http://127.0.0.1:{server.server_port}{address}"):
                raise RuntimeError('found no browser to open. Write the page with program.save("program.html") instead')
            if not sent.wait(_WAIT):
                raise RuntimeError(f"the browser did not ask for the page within {_WAIT} seconds. "
                                   'Write it with program.save("program.html") instead')
        finally:
            server.shutdown()
