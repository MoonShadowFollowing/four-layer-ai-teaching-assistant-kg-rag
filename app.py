"""Local-only classroom app. No third-party packages or remote assets.

Routes
------
GET  /                              单页应用（五视图）
GET  /style.css /integrated.js      前端静态资源（web/ 目录）
GET  /crossrag.html                 第五阶段独立页面（也可作为视图五内嵌）
GET  /fewshot.html /fewshot-real.html  小样本模拟与真实初步实验页
GET  /figures/<name>.svg            实验结果图表（results/ 下的只读 SVG）
GET  /api/questions /api/infer      课程单元与风险推理
GET  /api/experiments               搜索层默认/压力预算指标、GA 记录、失败案例
GET  /api/decision                  决策层实验（表 3-1、表 3-2）
GET  /api/crossrag/data|results|stress|ollama   跨语言检索与校验实验
GET  /api/health                    部署自检：Python 版本与结果文件完整性
POST /api/infer /api/search /api/crossrag/query
"""
import argparse,json,platform,re,webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from crossrag.engine import Engine
CROSSRAG=Engine()
from integration import ROOT,UNITS,questions,recommend,run_query

SVG_NAME=re.compile(r'^[a-z0-9_]+\.svg$')
ARTIFACTS=('crossrag/results.json','crossrag/stress.json','crossrag/ollama_results.json',
           'results/metrics.json','results/experiment_summary.json','fewshot/真实实验汇总.json')

class Handler(BaseHTTPRequestHandler):
    def reply(self,data,status=200):
        raw=json.dumps(data,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def load(self,*parts):
        return json.loads((ROOT.joinpath(*parts)).read_text(encoding='utf-8'))
    def do_GET(self):
        if self.path=='/api/crossrag/data': return self.reply(CROSSRAG.data)
        if self.path=='/api/crossrag/results': return self.reply(self.load('crossrag','results.json'))
        if self.path=='/api/crossrag/stress': return self.reply(self.load('crossrag','stress.json'))
        if self.path=='/api/crossrag/ollama':
            data=self.load('crossrag','ollama_results.json'); summary=data.get('summary') or {}
            first=next(iter(summary.values()),None) or {}
            return self.reply({'model':data.get('model'),'summary':summary,'n':first.get('n'),
                               'interception_stats':data.get('interception_stats')})
        if self.path=='/api/questions': return self.reply({'questions':questions(),'units':UNITS})
        if self.path=='/api/experiments':
            return self.reply({name:self.load('results',file) for name,file in {'metrics':'metrics.json','stress':'stress_budget8.json','ga':'ga_history.json','failures':'failures.json'}.items()})
        if self.path=='/api/decision': return self.reply(self.load('results','experiment_summary.json'))
        if self.path=='/api/continuity': return self.reply(self.load('fewshot','knowledge_extended.json'))
        if self.path=='/api/health':
            artifacts={}
            for rel in ARTIFACTS:
                f=ROOT/rel; artifacts[rel]={'exists':f.exists(),'bytes':f.stat().st_size if f.exists() else 0}
            return self.reply({'status':'ok','python':platform.python_version(),'artifacts':artifacts,
                               'questions':len(questions()),'docs':len(CROSSRAG.data.get('documents',[]))})
        if self.path.startswith('/figures/'):
            name=self.path[len('/figures/'):]
            if not SVG_NAME.match(name): self.send_error(404); return
            file=ROOT/'results'/name
            if not file.exists(): self.send_error(404); return
            raw=file.read_bytes(); self.send_response(200); self.send_header('Content-Type','image/svg+xml; charset=utf-8')
            self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        allowed={'/':'web/index.html','/style.css':'web/style.css','/integrated.js':'web/integrated.js',
                 '/crossrag.html':'web/crossrag.html','/fewshot.html':'web/fewshot-sim.html','/fewshot-real.html':'web/fewshot-real.html'}
        if self.path not in allowed: self.send_error(404); return
        file=ROOT/allowed[self.path]; raw=file.read_bytes()
        mime='text/html' if self.path in ('/','/fewshot.html','/fewshot-real.html','/crossrag.html') else ('text/css' if self.path.endswith('.css') else 'text/javascript')
        self.send_response(200); self.send_header('Content-Type',mime+'; charset=utf-8'); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw)
    def do_POST(self):
        try:
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'): return self.reply({'error':'请求来源不匹配'},403)
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<16000: raise ValueError('请求大小异常')
            payload=json.loads(self.rfile.read(size))
            if self.path=='/api/crossrag/query': return self.reply(CROSSRAG.query(payload.get('question',''),payload.get('method','hybrid'),payload.get('draft',''),bool(payload.get('use_llm',False))))
            if self.path=='/api/infer': return self.reply(recommend(payload))
            if self.path=='/api/search':
                q=next((q for q in questions() if q['id']==payload.get('question_id')),None)
                if not q: raise ValueError('题目不存在')
                budget=int(payload.get('budget',160))
                if not 1<=budget<=1000: raise ValueError('搜索预算应为1至1000')
                return self.reply({'question':q,'result':run_query(q,payload.get('method','hybrid'),budget=budget,use_llm=bool(payload.get('use_llm',False)))})
            self.reply({'error':'接口不存在'},404)
        except (ValueError,TypeError,KeyError,RuntimeError) as e: self.reply({'error':str(e)},400)
        except Exception as e: self.reply({'error':type(e).__name__+': '+str(e)},500)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--port',type=int,default=8766); p.add_argument('--no-browser',action='store_true'); a=p.parse_args()
    try: server=ThreadingHTTPServer(('127.0.0.1',a.port),Handler)
    except OSError as e: raise SystemExit('端口不可用，请运行 python app.py --port 8767。'+str(e))
    url=f'http://127.0.0.1:{a.port}'; print('Open '+url,flush=True)
    if not a.no_browser: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
