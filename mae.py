import math

import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from dinov2.layers import CrossAttentionBlock, MemEffAttention
from dinov2.layers import NestedTensorBlock as Block
from util.pos_embed import get_2d_sincos_pos_embed


class MAE(nn.Module):
    def __init__(self, level, decoder_embed_dim=384, input_size=672, out_channels=3):
        super(MAE, self).__init__()
        self.level = level

        if 'dinov2' in level:
            self.encoder = torch.hub.load('facebookresearch/dinov2', level)
        else:
            self.encoder = torch.hub.load('facebookresearch/dino:main', level)
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.embed_dim = self.encoder.embed_dim
        self.num_register_tokens = getattr(self.encoder, 'num_register_tokens', 0)
        self.num_patches = self.encoder.patch_embed.num_patches
        self.decoder_embed = nn.Linear(self.embed_dim, decoder_embed_dim)
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, self.embed_dim))
        """self.decoder_blocks = nn.ModuleList([
            CrossAttentionBlock(
                encoder_dim=self.embed_dim, decoder_dim=decoder_embed_dim, num_heads=6, mlp_ratio=4.0,
                qkv_bias=True, norm_layer=nn.LayerNorm)]
        )"""
        self.decoder_blocks = nn.ModuleList([
            Block(dim=self.embed_dim, num_heads=6, mlp_ratio=4.0, qkv_bias=True, norm_layer=nn.LayerNorm, attn_class=MemEffAttention, init_values=1)
            for _ in range(12)
        ])
        self.patch_size = self.encoder.patch_embed.patch_size[0]
        self.h = self.w = input_size // self.patch_size
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.out_channels = out_channels
        self.decoder_pred = nn.Linear(decoder_embed_dim, self.patch_size**2 * self.out_channels, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(math.sqrt(self.num_patches)), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        torch.nn.init.trunc_normal_(self.mask_token, std=0.02)

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def interpolate_pos_encoding(self, x, w, h):
        previous_dtype = x.dtype
        npatch = x.shape[1] - 1
        N = self.decoder_pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.decoder_pos_embed
        pos_embed = self.decoder_pos_embed.float()
        class_pos_embed = pos_embed[:, 0]

        patch_pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        w0 = w
        h0 = h
        M = int(math.sqrt(N))  # Recover the number of patches in each dimension
        assert N == M * M
        kwargs = {}
        if self.encoder.interpolate_offset:
            # Historical kludge: add a small number to avoid floating point error in the interpolation, see https://github.com/facebookresearch/dino/issues/8
            # Note: still needed for backward-compatibility, the underlying operators are using both output size and scale factors
            sx = float(w0 + self.encoder.interpolate_offset) / M
            sy = float(h0 + self.encoder.interpolate_offset) / M
            kwargs["scale_factor"] = (sx, sy)
        else:
            # Simply specify an output size instead of a scale factor
            kwargs["size"] = (w0, h0)
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, M, M, dim).permute(0, 3, 1, 2),
            mode="bicubic",
            antialias=self.encoder.interpolate_antialias,
            **kwargs,
        )
        assert (w0, h0) == patch_pos_embed.shape[-2:]
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1).to(previous_dtype)

    def forward_masking(self, x, mask_ratio=0.75):
        B, nc, w, h = x.shape

        x = self.encoder.patch_embed(x)
        x = torch.cat((self.encoder.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = x + self.encoder.interpolate_pos_encoding(x, w, h)
        cls_token = x[:, :1, :]
        x = x[:, 1:, :]
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        x = torch.cat((cls_token, x), dim=1)
        if self.encoder.register_tokens is not None:
            x = torch.cat(
                (
                    x[:, :1],
                    self.encoder.register_tokens.expand(x.shape[0], -1, -1),
                    x[:, 1:],
                ),
                dim=1,
            )
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)

        return x, mask, ids_restore

    def forward_masking_decode(self, x, ids_restore):
        x = self.decoder_embed(x)
        B, N, C = x.shape
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 + self.num_register_tokens - x.shape[1], 1).to(x.device)
        x_ = torch.cat([x[:, 1 + self.num_register_tokens:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x_.shape[-1]))
        x = torch.cat([x[:, :1 + self.num_register_tokens, :], x_], dim=1)
        pos_embed = self.interpolate_pos_encoding(x, self.w, self.h)
        x = torch.cat(
            (x[:, :1] + pos_embed[:, :1], x[:, 1:1 + self.num_register_tokens], x[:, 1 + self.num_register_tokens:] + pos_embed[:, 1:]), dim=1
        )
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        x = x[:, 1 + self.num_register_tokens:]
        return x

    def forward_encode(self, x):
        with torch.no_grad():
            if 'dinov2' in self.level:
                x = self.encoder.prepare_tokens_with_masks(x)
            else:
                x = self.encoder.prepare_tokens(x)
            for blk in self.encoder.blocks:
                x = blk(x)
            x = self.encoder.norm(x)
        return x

    def forward_decoder(self, x):
        x = self.decoder_embed(x)
        B, N, C = x.shape
        N = N - 1 - self.num_register_tokens  # remove cls token and register tokens
        h = w = int(N ** 0.5)
        pos_embed = self.interpolate_pos_encoding(x, w, h)
        x = torch.cat(
            (x[:, :1] + pos_embed[:, :1], x[:, 1:1 + self.num_register_tokens], x[:, 1 + self.num_register_tokens:] + pos_embed[:, 1:]), dim=1
        )
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        x = x[:, 1 + self.num_register_tokens:]
        return x

    def forward(self, x, masking=True, mask_ratio=0.75, encode_dino=True, kernel_size=17):
        self.encoder.eval()
        input_tensor = x.clone()
        if masking:
            x, mask, ids_restore = self.forward_masking(x, mask_ratio)
            x = self.forward_masking_decode(x, ids_restore)
        else:
            x = self.forward_encode(x)
            x = self.forward_decoder(x)
            mask = None
        pred = self.unpatchify(x)
        if encode_dino:
            input_tensor = gaussian_blur(input_tensor, kernel_size=kernel_size)
            pred_tensor = gaussian_blur(pred, kernel_size=kernel_size)
            input_feat = self.forward_encode(input_tensor)
            pred_feat = self.forward_encode(pred_tensor)
            input_feat = input_feat[:, 1 + self.num_register_tokens:]
            pred_feat = pred_feat[:, 1 + self.num_register_tokens:]
        else:
            input_feat = None
            pred_feat = None
        return pred, mask, input_feat, pred_feat

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        imgs: (N, 3, H, W)
        """
        p = self.patch_size
        h = w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.out_channels))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], self.out_channels, h * p, h * p))
        return imgs

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * 3))
        return x


def main():

    import matplotlib.pyplot as plt
    import numpy as np
    from PIL import Image
    from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    from torchvision import transforms
    path = '/home/localuser/tmp/mvtec_mdk/D0RM-AMA01-22/test/kokei/231P02BW0S_16_-30.jpg'

    image = Image.open(path).convert('RGB')
    img = np.array(image)
    input_size = 224 * 3
    pad_size = 32
    size = input_size - pad_size
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Pad(pad_size // 2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD)
    ])
    tensor = transform(image).unsqueeze(0)

    model = MAE(level='dinov2_vits14_reg')
    model.eval()
    res = model(tensor)
    imgs = model.unpatchify(res)
    img = imgs[0].permute(1, 2, 0).mul(255).clamp(0, 255).byte().cpu().numpy()
    plt.imshow(img)
    plt.axis('off')
    plt.show()


if __name__ == "__main__":
    main()
    main()
