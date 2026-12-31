"""The page and the places that show it. `e2e/viewer.e2e.ts` runs the page itself."""

import html
import json
import re
import socket
import struct
import sys
import threading
import types
import urllib.error
import urllib.parse
import urllib.request

import pytest
import torch

import tilecone
from tilecone import _show


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """A stand-in for the built app, which these tests do not need."""
    path = tmp_path / "viewer.html"
    path.write_text('<script type="application/json" id="tilecone-program">__TILECONE_PROGRAM__</script><p>é</p>', "utf-8")
    monkeypatch.setattr(_show, "VIEWER", path)


def program():
    return tilecone.capture(lambda x: x + x, torch.ones(3))


def carried(page: str) -> dict:
    return json.loads(re.search(r'id="tilecone-program">(.*?)</script>', page)[1])


def test_the_page_carries_the_program(viewer):
    dsl = 'a # </script><!-- "quoted" \\ é\n'
    page = _show.page(types.SimpleNamespace(dsl=dsl, groups=(tilecone.Group("</script>", ("a", "b")),)))
    assert carried(page) == {"dsl": dsl, "groups": [{"name": "</script>", "operations": ["a", "b"]}]}
    assert page.endswith("<p>é</p>") and page.count("</script>") == 1


def test_save_writes_a_page_or_the_source(viewer, tmp_path):
    shown = program()
    shown.save(tmp_path / "a.HTML")
    shown.save(tmp_path / "a.tc")
    assert carried((tmp_path / "a.HTML").read_text("utf-8")) == {"dsl": shown.dsl, "groups": []}
    assert (tmp_path / "a.tc").read_text("utf-8") == shown.dsl


def test_without_a_viewer_the_message_says_how_to_build_it(tmp_path, monkeypatch):
    monkeypatch.setattr(_show, "VIEWER", tmp_path / "none.html")
    with pytest.raises(RuntimeError, match="npm run build:viewer"):
        program().save(tmp_path / "a.html")
    program().save(tmp_path / "a.tc")
    assert [p.name for p in tmp_path.iterdir()] == ["a.tc"]


def ipython(monkeypatch, shell):
    shown = []
    module = types.ModuleType("IPython")
    module.get_ipython = lambda: shell
    module.display = types.ModuleType("IPython.display")
    module.display.display = lambda data, raw: shown.append(data)
    monkeypatch.setitem(sys.modules, "IPython", module)
    monkeypatch.setitem(sys.modules, "IPython.display", module.display)
    return shown


def test_a_notebook_shows_the_page_in_a_sandboxed_frame(viewer, monkeypatch, capsys):
    shown = ipython(monkeypatch, types.SimpleNamespace(kernel=object()))
    assert tilecone.show(lambda x: (x + x, x @ x), torch.ones(3, 3), output=0, height=500) is None
    [data] = shown
    attributes = dict(re.findall(r'(\w+)="([^"]*)"', data["text/html"]))
    # `allow-same-origin` would let the frame reach the notebook.
    assert attributes["sandbox"] == "allow-scripts allow-downloads" and "height: 500px" in attributes["style"]
    assert "add_1 = add(x, x)" in carried(html.unescape(attributes["srcdoc"]))["dsl"]
    assert capsys.readouterr().out == "Note: the call also returns a tensor of shape [3, 3], which the program leaves out.\n"


@pytest.mark.parametrize("where", ["a script", "IPython in a terminal", "a notebook, asked for a browser"])
def test_the_browser_is_served_the_page_once(viewer, monkeypatch, where):
    shown = ipython(monkeypatch, types.SimpleNamespace(kernel=object()) if "notebook" in where else types.SimpleNamespace())
    if where == "a script":
        monkeypatch.delitem(sys.modules, "IPython")
    asked, pages, refused = [], [], []

    def browse(url):
        asked.append(url)

        def visit():
            with pytest.raises(urllib.error.HTTPError) as other:
                urllib.request.urlopen(url.rsplit("/", 1)[0] + "/favicon.ico")
            refused.append(other.value.code)
            pages.append(urllib.request.urlopen(url).read().decode("utf-8"))

        visitor.append(threading.Thread(target=visit))
        visitor[0].start()
        return True

    visitor = []
    monkeypatch.setattr("webbrowser.open", browse)
    program().show(browser="asked" in where)
    visitor[0].join()
    assert carried(pages[0])["dsl"] == program().dsl and refused == [404] and shown == []
    assert asked[0].startswith("http://127.0.0.1:")
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(asked[0])


def test_no_browser_names_the_file_instead(viewer, monkeypatch):
    monkeypatch.setattr("webbrowser.open", lambda url: False)
    with pytest.raises(RuntimeError, match=r'program\.save\("program\.html"\)'):
        program().show(browser=True)
    monkeypatch.setattr("webbrowser.open", lambda url: True)
    monkeypatch.setattr(_show, "_WAIT", 0.05)
    with pytest.raises(RuntimeError, match="did not ask for the page"):
        program().show(browser=True)


def test_a_dropped_request_is_answered_again_in_silence(viewer, monkeypatch, capfd):
    """A browser may open a connection it does not use, and drop one it did."""
    # Larger than the socket's buffers, so that the server is still writing when it is dropped.
    monkeypatch.setattr(_show, "page", lambda _: "x" * 20_000_000)
    answers = []

    def visit(host, port, path):
        idle = socket.create_connection((host, port))
        dropped = socket.create_connection((host, port))
        dropped.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        dropped.sendall(f"GET {path} HTTP/1.0\r\n\r\n".encode())
        dropped.recv(100)
        dropped.close()
        answers.append(len(urllib.request.urlopen(f"http://{host}:{port}{path}").read()))
        idle.close()

    visitors = []

    def browse(url):
        address = urllib.parse.urlsplit(url)
        visitors.append(threading.Thread(target=visit, args=(address.hostname, address.port, address.path)))
        visitors[0].start()
        return True

    monkeypatch.setattr("webbrowser.open", browse)
    program().show(browser=True)
    visitors[0].join()
    assert answers == [20_000_000] and capfd.readouterr().err.count("Traceback") == 0


def test_a_module_that_only_looks_like_ipython_is_no_notebook(monkeypatch):
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    assert _show.in_notebook() is False
