"""小张量单元测试。不需要数据集，不修改训练目录。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import numpy as np
from dataset import augment, spatial
from models import Block, Encoder, build
from metrics import classify, stat
from verify import architecture


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(13)

    def test_all_models(self):
        with TemporaryDirectory() as folder:
            (Path(folder)/"tables").mkdir()
            architecture(Path(folder))

    def test_permutation(self):
        x=torch.arange(6*1024).view(2,3,32,32)
        order=torch.randperm(1024)
        y=spatial(x,order)
        self.assertTrue(torch.equal(spatial(y,order.argsort()),x))
        self.assertTrue(torch.equal(y[:,1]-y[:,0],torch.full_like(x[:,0],1024)))

    def test_augmentation(self):
        x=torch.randn(2,3,32,32)
        a=augment(x,torch.Generator().manual_seed(5))
        b=augment(x,torch.Generator().manual_seed(5))
        self.assertEqual(x.shape,a.shape)
        self.assertTrue(torch.equal(a,b))

    def test_attention(self):
        enc=Encoder().eval()
        x=torch.randn(2,64,128)
        q,k,v=enc.qkv(enc.norm1(x)).reshape(2,64,3,4,32).permute(2,0,3,1,4)
        attn=torch.nn.functional.scaled_dot_product_attention(q,k,v)
        res=x+enc.out(attn.transpose(1,2).reshape(2,64,128))
        torch.testing.assert_close(enc(x),res+enc.ff(res),atol=2e-6,rtol=2e-5)

    def test_skip(self):
        x=torch.randn(3,8,8,8)
        block=Block(8,True).eval()
        for p in block.parameters():
            p.detach().zero_()
        self.assertTrue(torch.equal(block(x),x.relu()))
        block.residual=False
        self.assertEqual(block(x).abs().max().item(),0)

    def test_stats(self):
        cm,m=classify(np.arange(10),np.eye(10))
        self.assertEqual(cm.trace(),10)
        self.assertAlmostEqual(m["f1"],100.)
        _,m=classify(np.arange(10),np.zeros((10,10)))
        self.assertAlmostEqual(m["recall"],10.)
        self.assertAlmostEqual(stat([1,2,3])["var"],1.)

    def test_no_eval_dropout(self):
        x=torch.randn(2,3,32,32)
        for key in ("E01","E02","E03"):
            m=build(key).eval()
            torch.testing.assert_close(m(x)[0],m(x)[0],rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
