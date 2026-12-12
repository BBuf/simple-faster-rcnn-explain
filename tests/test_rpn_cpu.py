"""Run the proposal network on CPU without importing the detector or CuPy."""

import unittest

import numpy as np
import torch

from model.region_proposal_network import (
    RegionProposalNetwork,
    _enumerate_shifted_anchor,
    _enumerate_shifted_anchor_torch,
)
from model.utils.bbox_tools import generate_anchor_base
from model.utils.creator_tool import ProposalCreator


def make_rpn(**options):
    params = dict(nms_backend="numpy", n_test_post_nms=2)
    params.update(options)
    model = RegionProposalNetwork(in_channels=1, mid_channels=1, ratios=[1],
                                  anchor_scales=[1], proposal_creator_params=params)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.conv1.weight[0, 0, 1, 1] = 1  # Identity on positive inputs
        model.score.weight[1, 0, 0, 0] = 1  # Foreground logit = input
    return model.eval()


class ProposalTests(unittest.TestCase):
    def test_anchor_order(self):
        base = generate_anchor_base()
        expected = np.array([box + [y, x, y, x]
                             for y in (0, 16) for x in (0, 16, 32)
                             for box in base], dtype=np.float32)
        self.assertEqual(expected.shape, (54, 4))
        np.testing.assert_array_equal(_enumerate_shifted_anchor(base, 16, 2, 3), expected)
        actual = _enumerate_shifted_anchor_torch(torch.from_numpy(base), 16, 2, 3)
        np.testing.assert_array_equal(actual.numpy(), expected)

    def test_batched_forward(self):
        model = make_rpn()
        features = torch.arange(1, 7, dtype=torch.float32).reshape(1, 1, 2, 3)
        features = torch.cat((features, features.flip((2, 3))))
        with torch.no_grad():
            locs, scores, boxes, batch, anchors = model(features, (32, 48))
        self.assertEqual(tuple(locs.shape), (2, 6, 4))
        self.assertEqual(tuple(scores.shape), (2, 6, 2))
        np.testing.assert_array_equal(locs.numpy(), np.zeros((2, 6, 4)))
        np.testing.assert_array_equal(scores[:, :, 1].numpy(), features.reshape(2, 6).numpy())
        np.testing.assert_array_equal(anchors[[0, 5]], [[0, 0, 16, 16], [16, 32, 32, 48]])
        np.testing.assert_array_equal(batch, [0, 0, 1, 1])
        np.testing.assert_array_equal(boxes, [[16, 32, 32, 48], [16, 16, 32, 32],
                                              [0, 0, 16, 16], [0, 16, 16, 32]])

    def test_clipping_and_empty_proposals(self):
        model = make_rpn()
        with torch.no_grad():
            _, _, boxes, batch, _ = model(torch.ones(1, 1, 1, 1), (15, 16))
        self.assertEqual(boxes.shape, (0, 4))
        self.assertEqual(batch.shape, (0,))

    def test_equal_iou_suppresses_lower_score(self):
        model = make_rpn(nms_thresh=0.5, min_size=1)
        boxes = np.array([[0, 0, 2, 4], [0, 0, 4, 4], [7, 7, 10, 10]], np.float32)
        keep = model.proposal_layer(np.zeros_like(boxes), np.array([0.8, 0.9, 0.7]),
                                    boxes, (10, 10))
        np.testing.assert_array_equal(keep, boxes[[1, 2]])

    def test_backend_is_explicit(self):
        self.assertEqual(ProposalCreator(None).nms_backend, "cupy")
        with self.assertRaises(ValueError):
            ProposalCreator(None, nms_backend="typo")


if __name__ == "__main__":
    unittest.main()
