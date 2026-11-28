import torch
from torch import nn

from src.segmentation import DinoV3SegmentationDecoder, DinoV3ViTS16Segmenter


def test_decoder_maps_patch_tokens_to_full_field():
    decoder = DinoV3SegmentationDecoder(feature_dim=8, decoder_dim=16, blocks=1)
    logits = decoder(torch.randn(2, 4, 8), (2, 2), (32, 48))
    assert logits.shape == (2, 1, 32, 48)
    assert torch.isfinite(logits).all()


def test_segmenter_uses_patch_tokens_without_masks():
    class FakeEncoder(nn.Module):
        def forward(self, images, **kwargs):
            batch = images.shape[0]
            return {"x_norm_clstoken": torch.zeros(batch, 8), "x_norm_patchtokens": torch.randn(batch, 4, 8)}

    model = DinoV3ViTS16Segmenter(FakeEncoder(), feature_dim=8, decoder_dim=8, freeze_backbone=False)
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 1, 32, 32)


def test_decoder_rejects_inconsistent_grid():
    decoder = DinoV3SegmentationDecoder(feature_dim=4, decoder_dim=4, blocks=1)
    try:
        decoder(torch.randn(1, 5, 4), (2, 2), (16, 16))
    except ValueError as error:
        assert "grid_size" in str(error)
    else:
        raise AssertionError("inconsistent token grid should fail loudly")
