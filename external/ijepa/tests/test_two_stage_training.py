import copy
import os
import tempfile
import unittest

import torch

from app.vjepa.utils import load_weights
from src.models.vision_transformer import VisionTransformer


def make_model():
    return VisionTransformer(
        img_size=32,
        patch_size=16,
        num_frames=4,
        tubelet_size=2,
        embed_dim=32,
        depth=1,
        num_heads=4,
        use_st_attention=True,
        use_hypergraph=True,
        hypergraph_k=3,
    )


class TwoStageTrainingTests(unittest.TestCase):
    def test_stage_one_bypasses_temporal_attention(self):
        model = make_model()
        model.set_stage(1)
        output = model(torch.randn(2, 3, 4, 32, 32))
        output.square().mean().backward()

        block = model.blocks[0]
        self.assertTrue(block.bypass_temporal)
        self.assertIsNotNone(block.attn.qkv.weight.grad)
        self.assertIsNone(block.attn2.qkv.weight.grad)
        self.assertIsNone(model.hypergraph_module.theta.weight.grad)


    def test_stage_two_freezes_spatial_path_and_trains_temporal_hypergraph(self):
        model = make_model()
        model.set_stage(2)
        output = model(torch.randn(2, 3, 4, 32, 32))
        output.square().mean().backward()

        block = model.blocks[0]
        self.assertFalse(block.bypass_temporal)
        self.assertIsNone(block.attn.qkv.weight.grad)
        self.assertIsNone(block.mlp.fc1.weight.grad)
        self.assertIsNotNone(block.attn2.qkv.weight.grad)
        self.assertIsNotNone(model.hypergraph_module.theta.weight.grad)
        self.assertIsNotNone(model.hypergraph_module.raw_tau.grad)


    def test_stage_one_checkpoint_can_warm_start_stage_two(self):
        stage_one = make_model()
        stage_one.set_stage(1)
        predictor = torch.nn.Linear(3, 3)
        target_encoder = copy.deepcopy(stage_one)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = os.path.join(temp_dir, 'stage-one.pth.tar')
            torch.save({
                'encoder': stage_one.state_dict(),
                'predictor': predictor.state_dict(),
                'target_encoder': target_encoder.state_dict(),
            }, checkpoint_path)

            stage_two = make_model()
            stage_two.set_stage(2)
            predictor_two = torch.nn.Linear(3, 3)
            target_two = copy.deepcopy(stage_two)
            load_weights(checkpoint_path, stage_two, predictor_two, target_two)

            self.assertTrue(torch.equal(
                stage_one.blocks[0].attn.qkv.weight,
                stage_two.blocks[0].attn.qkv.weight,
            ))


if __name__ == '__main__':
    unittest.main()
