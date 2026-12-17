"""Local, dependency-free CampusGPT web server. Run: python app.py"""
import argparse
import json
import os
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from raglab.engine import Engine, Config
from raglab.generator import generate_from_env

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"

@lru_cache(maxsize=24)
def get_engine(config):
    return Engine(config)

class Handler(BaseHTTPRequestHandler):
    def json_response(self,status,data):
        body = json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type","application/json; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        assets = {"/":("index.html","text/html"),"/style.css":("style.css","text/css"),"/app.js":("app.js","text/javascript")}
        if self.path in assets:
            name,typ = assets[self.path]
            body = (WEB/name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type",typ+"; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        elif self.path=="/api/info":
            engine = get_engine(Config())
            self.json_response(200,{"documents":len(engine.docs),"sentences":len(engine.sentences),"llm_enabled":self.server.llm_enabled,"titles":[{"id":k,"title":s[0].title} for k,s in engine.docs.items()]})
        elif self.path=="/api/benchmark":
            file = ROOT/"results"/"test_extractive_summary.json"
            self.json_response(200,json.loads(file.read_text()) if file.exists() else [])
        else:
            self.json_response(404,{"error":"Not found"})

    def do_POST(self):
        if self.path!="/api/ask":
            return self.json_response(404,{"error":"Not found"})
        try:
            if not self.headers.get("Content-Type","").startswith("application/json"):
                return self.json_response(415,{"error":"JSON body required"})
            length=int(self.headers.get("Content-Length","0"))
            if not 0 < length <= 8192:
                return self.json_response(400,{"error":"Invalid body length"})
            payload=json.loads(self.rfile.read(length))
            if not isinstance(payload,dict):
                raise ValueError("Expected a JSON object.")
            config=Config(method=str(payload.get("method","bm25")),chunk_size=int(payload.get("chunk_size",2)),top_k=int(payload.get("top_k",2)),min_coverage=float(payload.get("min_coverage",.46)))
            question=payload.get("question","")
            mode=payload.get("mode","extractive")
            engine=get_engine(config)
            if mode=="llm":
                if not self.server.llm_enabled:
                    return self.json_response(400,{"error":"Generative mode is not enabled."})
                output=generate_from_env(engine,question)
            elif mode=="extractive":
                output=engine.answer(question)
            else:
                raise ValueError("Unknown answer mode.")
            self.json_response(200,output)
        except (ValueError,TypeError,OverflowError) as exc:
            self.json_response(400,{"error":str(exc)})
        except RuntimeError as exc:
            self.json_response(502,{"error":str(exc)})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--enable-llm",action="store_true",help="Enable optional external generation with configured endpoint.")
    args=p.parse_args()
    if args.enable_llm and not (os.getenv("RAG_LLM_ENDPOINT") and os.getenv("RAG_LLM_MODEL")):
        p.error("Set RAG_LLM_ENDPOINT and RAG_LLM_MODEL first.")
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    server.llm_enabled=args.enable_llm
    print(f"CampusGPT is running at http://127.0.0.1:{args.port} (Ctrl+C to stop)",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
if __name__=="__main__":
    main()
