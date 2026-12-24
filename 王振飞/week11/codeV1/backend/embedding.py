"""Keep the local GPU model in one persistent Python worker, independent of HTTP cancellation."""
import json
import math
import os
import queue
import subprocess
import threading
from pathlib import Path

class Embedder:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.info = None
        self.lock = threading.Lock()
        self.closed = False

    def _stop(self):
        if self.process:
            self.process.kill()
            self.process.wait(timeout=10)
            self.process.stdin.close()
            self.process.stdout.close()
        self.process = None
        self.info = None

    def embed(self, text, query=False):
        with self.lock:
            if self.closed:
                raise RuntimeError('Embedding 已关闭')
            try:
                if not self.process or self.process.poll() is not None:
                    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8', 'EMBEDDING_MODEL_PATH': self.config.embedding_model_path, 'EMBEDDING_DEVICE': self.config.embedding_device}
                    self.process = subprocess.Popen([self.config.embedding_python, str(Path(__file__).with_name('embedding_worker.py'))], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding='utf-8', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                    self.lines = queue.Queue()
                    def read_lines(stream, lines):
                        try:
                            for line in stream:
                                lines.put(line)
                        finally:
                            lines.put(None)
                    threading.Thread(target=read_lines, args=(self.process.stdout, self.lines), daemon=True).start()
                    self.info = json.loads(self.lines.get(timeout=180) or '{}')
                    if not self.info.get('ready') or self.info.get('dimension') != 1024:
                        raise RuntimeError('Embedding 维度错误')
                self.process.stdin.write(json.dumps({'id': 1, 'texts': [text], 'query': query}, ensure_ascii=False) + '\n')
                self.process.stdin.flush()
                data = json.loads(self.lines.get(timeout=60) or '{}')
                if data.get('error'):
                    raise RuntimeError('Embedding 模型推理失败')
                vector = data['vectors'][0]
                if len(vector) != 1024 or not all(math.isfinite(v) for v in vector):
                    raise ValueError('Embedding 输出错误')
                self.info['device'] = data.get('device', self.info['device'])
                return vector
            except Exception as error:
                self.last_error = f'{type(error).__name__}: {error}'
                self._stop()
                raise RuntimeError('本地 Embedding 暂不可用') from None

    def close(self):
        self.closed = True
        # Interrupt a model load/generation before waiting for the serialized worker.
        if self.process and self.process.poll() is None:
            self.process.kill()
        with self.lock:
            self._stop()
