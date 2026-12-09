"""STTN architecture shared by ONNX export and native CUDA inference."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class Deconv(nn.Module):
    def __init__(self, input_channel: int, output_channel: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(input_channel, output_channel, kernel_size=3, stride=1, padding=1)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = F.interpolate(value, scale_factor=2, mode="bilinear", align_corners=True)
        return self.conv(value)


class Attention(nn.Module):
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        return torch.matmul(F.softmax(scores, dim=-1), value)


class MultiHeadedAttention(nn.Module):
    def __init__(self, patch_sizes: tuple[tuple[int, int], ...], channels: int) -> None:
        super().__init__()
        self.patch_sizes = patch_sizes
        self.query_embedding = nn.Conv2d(channels, channels, kernel_size=1)
        self.value_embedding = nn.Conv2d(channels, channels, kernel_size=1)
        self.key_embedding = nn.Conv2d(channels, channels, kernel_size=1)
        self.output_linear = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.attention = Attention()

    def forward(self, value: torch.Tensor, batch: int, channels: int) -> torch.Tensor:
        batch_time, _, height, width = value.size()
        time = batch_time // batch
        head_channels = channels // len(self.patch_sizes)
        queries = torch.chunk(self.query_embedding(value), len(self.patch_sizes), dim=1)
        keys = torch.chunk(self.key_embedding(value), len(self.patch_sizes), dim=1)
        values = torch.chunk(self.value_embedding(value), len(self.patch_sizes), dim=1)
        outputs: list[torch.Tensor] = []
        for (patch_width, patch_height), query, key, item in zip(
            self.patch_sizes,
            queries,
            keys,
            values,
            strict=True,
        ):
            output_width = width // patch_width
            output_height = height // patch_height
            query = query.view(batch, time, head_channels, output_height, patch_height, output_width, patch_width)
            query = query.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
            query = query.view(batch, time * output_height * output_width, head_channels * patch_height * patch_width)
            key = key.view(batch, time, head_channels, output_height, patch_height, output_width, patch_width)
            key = key.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
            key = key.view(batch, time * output_height * output_width, head_channels * patch_height * patch_width)
            item = item.view(batch, time, head_channels, output_height, patch_height, output_width, patch_width)
            item = item.permute(0, 1, 3, 5, 2, 4, 6).contiguous()
            item = item.view(batch, time * output_height * output_width, head_channels * patch_height * patch_width)
            attended = self.attention(query, key, item)
            attended = attended.view(batch, time, output_height, output_width, head_channels, patch_height, patch_width)
            attended = attended.permute(0, 1, 4, 2, 5, 3, 6).contiguous()
            outputs.append(attended.view(batch_time, head_channels, height, width))
        return self.output_linear(torch.cat(outputs, dim=1))


class FeedForward(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.conv(value)


class TransformerBlock(nn.Module):
    def __init__(self, patch_sizes: tuple[tuple[int, int], ...], channels: int) -> None:
        super().__init__()
        self.attention = MultiHeadedAttention(patch_sizes, channels)
        self.feed_forward = FeedForward(channels)

    def forward(self, value: torch.Tensor, batch: int, channels: int) -> torch.Tensor:
        value = value + self.attention(value, batch, channels)
        return value + self.feed_forward(value)


class InpaintGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        channels = 256
        patch_sizes = ((108, 60), (36, 20), (18, 10), (9, 5))
        self.transformer = nn.ModuleList(TransformerBlock(patch_sizes, channels) for _ in range(8))
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            Deconv(channels, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            Deconv(64, 64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
        )

    def forward(self, frames: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = frames.shape
        masked_frames = frames * (1.0 - masks)
        features = self.encoder(masked_frames.reshape(batch * time, channels, height, width))
        feature_channels = features.shape[1]
        for block in self.transformer:
            features = block(features, batch, feature_channels)
        output = torch.tanh(self.decoder(features))
        return output.reshape(batch, time, 3, height, width)


