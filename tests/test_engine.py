import unittest
import numpy as np
import pandas as pd
from engine import ready_windows,make_window,inverse_target,fuse

class EngineTest(unittest.TestCase):
    def setUp(self):
        self.feats=["wind"]+[f"f{i}" for i in range(24)]
        self.meta={"fitur_full_model":self.feats,"target_model":"wind","scaler_y":{"scale":[.1],"min":[-.2]}}
        self.df=pd.DataFrame(np.ones((50,25)),columns=self.feats)
        self.df["timestamp"]=pd.date_range("2026-01-01",periods=50,freq="30min")
        self.df["tersedia_sejak"]=self.df["timestamp"]
        self.df["gap_panjang"]=0
    def test_window(self):
        _,x,idx=ready_windows(self.df,self.meta)
        self.assertEqual(idx,[47,48,49])
        self.assertEqual(make_window(x,idx[-1]).shape,(1,48,25))
    def test_availability(self):
        self.df.loc[47,"tersedia_sejak"]=self.df.timestamp.iloc[49]
        _,_,idx=ready_windows(self.df,self.meta)
        self.assertEqual(idx,[49])
    def test_gap(self):
        self.df.loc[10,"gap_panjang"]=1
        self.assertEqual(ready_windows(self.df,self.meta)[2],[])
    def test_scale(self):
        np.testing.assert_allclose(inverse_target([[.8]],self.meta),[[10]])
    def test_fusion(self):
        def fake(x,**kw):return np.full((len(x),8,48),2),None,None,None,np.ones(len(x),bool)
        out=fuse(np.ones((1,48,25),dtype=np.float32),self.meta,{"config":{}},fake)
        self.assertEqual(out.shape,(1,48,32))
        self.assertTrue((out[:,:,:8]==2).all())
        self.assertTrue((out[:,:,8:]==1).all())
if __name__=="__main__":unittest.main()
