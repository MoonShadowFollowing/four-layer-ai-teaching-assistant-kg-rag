"""Algorithm invariants and independent terminal checks."""
import unittest
from run import dataset, search, terminal, children, ValueModel

class SearchTests(unittest.TestCase):
    def test_gold_free_terminal(self):
        q={'start':'a','relations':['r','s'],'hops':2,'answers':['WRONG']}
        self.assertTrue(terminal(q,(['a','b','c'],['r','s'])))
        self.assertFalse(terminal(q,(['a','b','c'],['r','x'])))

    def test_all_engines_on_control_graph(self):
        graph={'a':[('r','b')],'b':[('s','c')],'c':[]}
        q={'start':'a','relations':['r','s'],'hops':2}
        for name in ('bfs','astar','mcts'):
            r=search(q,graph,method=name,budget=20)
            self.assertEqual(r['path'],(['a','b','c'],['r','s']))

    def test_cycle_and_expert(self):
        q={'hops':3,'relations':['r']*3}
        graph={'b':[('r','a'),('x','c'),('r','d')]}
        self.assertEqual(children(q,(['a','b'],['r']),graph,True),[(['a','b','d'],['r','r'])])

    def test_empty_frontier(self):
        for name in ('bfs','astar','mcts'):
            self.assertIsNone(search({'start':'a','relations':['r']*2,'hops':2},{'a':[]},method=name,budget=5)['path'])

    def test_dataset_and_results(self):
        entities,triples,qs,adj=dataset()
        self.assertEqual(len(qs),432)
        self.assertEqual({q['hops'] for q in qs},{2,3,4})
        for q in qs:
            r=search(q,adj,method='astar')
            self.assertIn(r['path'][0][-1],q['answers'])
            for a,relation,b in zip(r['path'][0],r['path'][1],r['path'][0][1:]): self.assertIn((a,relation,b),triples)
        domains={s:{q['domain'] for q in qs if q['split']==s} for s in ('train','validation','test')}
        self.assertFalse(domains['train'] & domains['test'])

    def test_classifier_learning(self):
        model=ValueModel(); model.fit([([1,1,1,1],1),([1,0,1,0],0)]*10)
        self.assertGreater(model.predict([1,1,1,1]),model.predict([1,0,1,0]))

if __name__=='__main__': unittest.main()
