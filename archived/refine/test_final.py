import sqlite3
import unittest
import numpy as np
from refine.final import Recommender,reciprocal,unit_range
from refine.method import candidate_scores,ranked,select,simple_graph,relevance,choose


class FinalTests(unittest.TestCase):
    def test_ties_and_constants(self):
        np.testing.assert_allclose(reciprocal(np.array([1.,1.,0.]),True),[1/61,1/62,0])
        np.testing.assert_equal(unit_range([0,0]),[0,0])
        np.testing.assert_equal(unit_range([3,3]),[1,1])
        self.assertEqual(choose({'simple':1,'complex':1.05}),'simple')

    def test_fused_ranking_matches_experiment(self):
        db=Recommender.__new__(Recommender)
        db.db=sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.db.executescript('CREATE TABLE docs(id,title,year); CREATE TABLE terms(token,postings);')
        db.ids=tuple(f'id{i:03d}' for i in range(130))
        db.db.executemany('INSERT INTO docs VALUES(?,?,2020)',[(i,i) for i in db.ids])
        rng=np.random.default_rng(129)
        db.x=rng.normal(size=(130,384)).astype('f')
        db.x/=np.linalg.norm(db.x,axis=1,keepdims=True)
        db.lengths=np.ones(130)
        db.avg=1.
        db.incoming=rng.integers(0,20,130,dtype=np.int32)
        pos=np.arange(0,130,3)
        row=np.column_stack([pos,np.ones(len(pos))]).astype('<u4').tobytes()
        db.db.execute("INSERT INTO terms VALUES('topic',?)",(row,))
        for text in ['topic TOPIC','unseen']:
            q=db.x[0]
            bm=np.zeros(130)
            if text.startswith('topic'): bm[pos]=1
            values=candidate_scores('mini_rrf',bm,None,db.x@q)
            pool=ranked(values)[:75]
            g=simple_graph('log',db.incoming[pool],None)
            expected=select(pool,relevance(values[pool],'minmax'),g,2,'none',{},None)
            actual=db.rank(text,q,30)
            self.assertEqual([a['paperId'] for a in actual],[db.ids[i] for i in expected])
            self.assertEqual(db.rank(text,q),actual[:15])
        for text,k in [('!!!',1),('abc',0),('abc',76)]:
            with self.assertRaises(ValueError): db.rank(text,db.x[0],k)
        with self.assertRaises(ValueError): db.rank('topic',np.zeros(384))
