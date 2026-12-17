"""Local, dependency-free CampusGPT web server. Run: python app.py"""
import argparse
import json
import os
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from raglab.documents import DocumentStore, DocumentStoreError
from raglab.engine import Engine, Config
from raglab.generator import generate_from_env

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

def get_engine(server, config):
    key = (config, server.document_store.revision)
    if key not in server.engine_cache:
        server.engine_cache[key] = Engine(config, docs=server.document_store.to_docs())
    return server.engine_cache[key]

def build_config(payload):
    rerank = payload.get("rerank", False)
    if isinstance(rerank, str):
        rerank = rerank.lower() in {"1", "true", "yes"}
    return Config(
        method=str(payload.get("method", "bm25")),
        chunk_size=int(payload.get("chunk_size", 2)),
        top_k=int(payload.get("top_k", 2)),
        min_coverage=float(payload.get("min_coverage", .46)),
        chunk_overlap=int(payload.get("chunk_overlap", 0)),
        semantic_model=str(payload.get("semantic_model", "sentence-transformers/all-MiniLM-L6-v2")),
        rerank=bool(rerank),
        reranker_model=str(payload.get("reranker_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
        rerank_pool_size=int(payload.get("rerank_pool_size", 20)),
        rrf_k=int(payload.get("rrf_k", 60)),
    )

def parse_multipart_file(content_type, body):
    if not content_type.startswith("multipart/form-data"):
        raise ValueError("Multipart form data required.")
    header = (
        f"Content-Type: {content_type}\r\n"
        "MIME-Version: 1.0\r\n\r\n"
    ).encode("ascii") + body
    message = BytesParser(policy=default).parsebytes(header)
    for part in message.iter_parts():
        filename = part.get_filename()
        if filename:
            data = part.get_payload(decode=True)
            if not isinstance(data, bytes):
                raise ValueError("Uploaded file could not be decoded.")
            return filename, data
    raise ValueError("No file was uploaded.")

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
        path = urlsplit(self.path).path
        assets = {"/":("index.html","text/html"),"/style.css":("style.css","text/css"),"/app.js":("app.js","text/javascript")}
        if path in assets:
            name,typ = assets[path]
            body = (WEB/name).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type",typ+"; charset=utf-8")
            self.send_header("Content-Length",str(len(body)))
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        elif path=="/api/info":
            engine = get_engine(self.server, Config())
            self.json_response(200,{
                "documents":len(engine.docs),
                "sentences":len(engine.sentences),
                "llm_enabled":self.server.llm_enabled,
                "titles":[{"id":k,"title":s[0].title} for k,s in engine.docs.items()],
                "document_list":self.server.document_store.list_documents(),
            })
        elif path=="/api/documents":
            self.json_response(200,self.server.document_store.list_documents())
        elif path.startswith("/api/documents/") and path.endswith("/passages"):
            document_id = unquote(path[len("/api/documents/"):-len("/passages")])
            try:
                self.json_response(200,self.server.document_store.passages(document_id))
            except DocumentStoreError as exc:
                self.json_response(404,{"error":str(exc)})
        elif path=="/api/search":
            params = parse_qs(urlsplit(self.path).query)
            question = params.get("question",[""])[0]
            if not isinstance(question,str) or not question.strip() or len(question)>500:
                return self.json_response(400,{"error":"Enter a question of 1 to 500 characters."})
            payload = {key: values[0] for key,values in params.items() if values}
            config = build_config(payload)
            engine = get_engine(self.server,config)
            retrieved = [
                {"id":chunk.id,"doc_id":chunk.doc_id,"title":chunk.title,
                 "text":chunk.text,"score":round(score,4)}
                for chunk,score in engine.retrieve(question.strip())
            ]
            self.json_response(200,{"question":question.strip(),"retrieved":retrieved,"config":config.__dict__})
        elif path=="/api/benchmark":
            file = ROOT/"results"/"test_extractive_summary.json"
            self.json_response(200,json.loads(file.read_text()) if file.exists() else [])
        else:
            self.json_response(404,{"error":"Not found"})

    def do_POST(self):
        path = urlsplit(self.path).path
        if path=="/api/documents":
            try:
                content_type = self.headers.get("Content-Type","")
                length = int(self.headers.get("Content-Length","0"))
                if not 0 < length <= MAX_UPLOAD_BYTES:
                    return self.json_response(400,{"error":"Upload size must be between 1 byte and 10 MB."})
                filename,data = parse_multipart_file(content_type,self.rfile.read(length))
                document = self.server.document_store.add_file(filename,data)
                self.json_response(201,{
                    "document":document.id,
                    "title":document.title,
                    "format":document.format,
                    "pages":len(document.pages),
                })
            except (DocumentStoreError,ValueError) as exc:
                self.json_response(400,{"error":str(exc)})
            return
        if path!="/api/ask":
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
            config=build_config(payload)
            question=payload.get("question","")
            mode=payload.get("mode","extractive")
            engine=get_engine(self.server,config)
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
        except ImportError as exc:
            self.json_response(503,{"error":f"Optional dependency unavailable: {exc}"})

    def do_DELETE(self):
        path=urlsplit(self.path).path
        prefix="/api/documents/"
        if not path.startswith(prefix):
            return self.json_response(404,{"error":"Not found"})
        document_id=unquote(path[len(prefix):])
        try:
            self.server.document_store.remove_document(document_id)
            self.json_response(200,{"removed":document_id})
        except DocumentStoreError as exc:
            self.json_response(404,{"error":str(exc)})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--enable-llm",action="store_true",help="Enable optional external generation with configured endpoint.")
    args=p.parse_args()
    provider=os.getenv("RAG_LLM_PROVIDER","openai").lower()
    if args.enable_llm:
        if not os.getenv("RAG_LLM_MODEL"):
            p.error("Set RAG_LLM_MODEL first.")
        if provider not in {"openai","gemini","ollama"}:
            p.error("RAG_LLM_PROVIDER must be openai, gemini, or ollama.")
        if provider=="openai" and not os.getenv("RAG_LLM_ENDPOINT"):
            p.error("Set RAG_LLM_ENDPOINT for the OpenAI-compatible provider.")
        if provider=="gemini" and not os.getenv("RAG_LLM_API_KEY"):
            p.error("Set RAG_LLM_API_KEY for the Gemini provider.")
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    server.llm_enabled=args.enable_llm
    server.document_store=DocumentStore(ROOT/"data"/"documents",ROOT/"data"/"uploads")
    server.engine_cache={}
    print(f"CampusGPT is running at http://127.0.0.1:{args.port} (Ctrl+C to stop)",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
if __name__=="__main__":
    main()
