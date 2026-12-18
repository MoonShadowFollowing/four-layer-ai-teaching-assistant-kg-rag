import webbrowser
from app import Handler,ThreadingHTTPServer
with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
 url=f'http://127.0.0.1:{server.server_port}/crossrag.html'
 print(url,flush=True)
 webbrowser.open(url)
 try:server.serve_forever()
 except KeyboardInterrupt:pass
