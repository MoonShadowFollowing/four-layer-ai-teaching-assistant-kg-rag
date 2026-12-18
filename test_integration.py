import hashlib,json,threading,unittest
from urllib.request import Request,urlopen
from integration import ROOT,StudentFrame,hybrid_infer,recommend,questions,graph,run_query
from app import Handler,ThreadingHTTPServer

class IntegrationTests(unittest.TestCase):
    def test_old_new_equal(self):
        for ratio in (.35,.55,.96):
            s=StudentFrame(prerequisite_ratio=ratio)
            self.assertEqual(recommend(s.__dict__)['previous'],hybrid_infer(s))
    def test_all_prerequisites_retained(self):
        data=recommend({'target':'training','prerequisite_ratio':0})
        self.assertTrue({'build','pretrain'} <= set(data['learning_schedule']))
        order=data['learning_schedule']
        from integration import UNITS
        for u in order:
            for p in UNITS[u]['prerequisites']: self.assertLess(order.index(p),order.index(u))
    def test_goal_and_edges(self):
        data=recommend({'target':'agent','prerequisite_ratio':.35})
        path=data['dependency_path'][0]; self.assertEqual(path['nodes'][-1],'agent')
        _,triples=graph()
        for a,r,b in zip(path['nodes'],path['relations'],path['nodes'][1:]): self.assertIn((a,r,b),triples)
    def test_queries(self):
        qs=questions(); self.assertEqual({q['hops'] for q in qs},{2,3,4})
        for q in qs:
            r=run_query(q); self.assertIsNotNone(r['path']); self.assertIn(r['path'][0][-1],q['answers'])
    def test_http(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler); thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            base=f'http://127.0.0.1:{server.server_port}'
            with urlopen(base) as r: self.assertIn(b'integrated.js',r.read())
            with urlopen(base+'/style.css') as r:self.assertEqual(r.status,200)
            with urlopen(base+'/fewshot-real.html') as r:
                self.assertIn('text/html',r.headers['Content-Type'])
                self.assertIn('27.68%',r.read().decode('utf-8'))
            with urlopen(base+'/fewshot.html') as r:
                self.assertEqual(r.status,200)
            with urlopen(base+'/api/experiments') as r:self.assertIn('stress',json.load(r))
            req=Request(base+'/api/infer',json.dumps({'target':'agent'}).encode(),{'Content-Type':'application/json'})
            with urlopen(req) as r:self.assertIn('previous',json.load(r))
            req=Request(base+'/api/infer',b'{"score":999}',{'Content-Type':'application/json'})
            from urllib.error import HTTPError
            with self.assertRaises(HTTPError) as err:urlopen(req)
            self.assertEqual(err.exception.code,400)
            q=questions()[0]
            req=Request(base+'/api/search',json.dumps({'question_id':q['id'],'method':'hybrid','budget':160}).encode(),{'Content-Type':'application/json'})
            with urlopen(req) as r:
                data=json.load(r);self.assertTrue(data['result']['path']);self.assertIn('candidates',data['result']['trace'][0])
        finally:server.shutdown();server.server_close()

if __name__=='__main__':unittest.main()
