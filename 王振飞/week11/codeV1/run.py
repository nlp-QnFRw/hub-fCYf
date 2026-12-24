"""python run.py: Python API plus independently served plain HTML page."""
import argparse
import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import uvicorn
from backend.config import Config, ROOT

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='寻知 Python Agent')
    parser.add_argument('--no-web',action='store_true',help='只在API端口提供网页，不另开5173静态服务器')
    parser.add_argument('--web-port',type=int,default=5173)
    args=parser.parse_args()
    config=Config()
    web=None
    if not args.no_web:
        handler=functools.partial(SimpleHTTPRequestHandler,directory=str(ROOT/'web'))
        web=ThreadingHTTPServer(('127.0.0.1',args.web_port),handler)
        threading.Thread(target=web.serve_forever,daemon=True).start()
        print(f'独立网页：http://127.0.0.1:{args.web_port}',flush=True)
    try:
        uvicorn.run('backend.app:app',host=config.host,port=config.port,log_level='info',timeout_graceful_shutdown=15)
    finally:
        if web:
            web.shutdown()
            web.server_close()
