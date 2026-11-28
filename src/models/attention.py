"""
attention.py

Attention mechanisms for the fog visibility estimation project.

The module contains:
- ChannelAttention
- SpatialAttention
- CBAM
- SEBlock
- CoordinateAttention

Author: Ilayda Ozturk
Project: TUBITAK 2209-A
"""

import torch
import torch.nn as nn


# =============================================================================
# Channel Attention
# =============================================================================

class ChannelAttention(nn.Module):
    """
    Channel attention module used in CBAM.

    The module learns which feature channels are more important by using
    both global average pooling and global max pooling.

    Expected input shape:
        [batch_size, channels, height, width]

    Output shape:
        Same as the input shape.
    """

    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than zero.")

        if reduction_ratio <= 0:
            raise ValueError(
                "reduction_ratio must be greater than zero."
            )

        reduced_channels = max(
            channels // reduction_ratio,
            1,
        )

        self.average_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Conv2d(
                channels,
                reduced_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                reduced_channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply channel attention to the input feature map.
        """

        average_features = self.average_pool(
            feature_map
        )

        max_features = self.max_pool(
            feature_map
        )

        average_attention = self.shared_mlp(
            average_features
        )

        max_attention = self.shared_mlp(
            max_features
        )

        attention_weights = self.sigmoid(
            average_attention + max_attention
        )

        return feature_map * attention_weights


# =============================================================================
# Spatial Attention
# =============================================================================

class SpatialAttention(nn.Module):
    """
    Spatial attention module used in CBAM.

    The module learns which spatial regions of a feature map are more
    important by combining channel-wise average and maximum projections.

    Expected input shape:
        [batch_size, channels, height, width]

    Output shape:
        Same as the input shape.
    """

    def __init__(
        self,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()

        if kernel_size not in (3, 7):
            raise ValueError(
                "kernel_size must be either 3 or 7."
            )

        padding = kernel_size // 2

        self.convolution = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply spatial attention to the input feature map.
        """

        average_projection = torch.mean(
            feature_map,
            dim=1,
            keepdim=True,
        )

        max_projection, _ = torch.max(
            feature_map,
            dim=1,
            keepdim=True,
        )

        combined_projection = torch.cat(
            [
                average_projection,
                max_projection,
            ],
            dim=1,
        )

        attention_weights = self.sigmoid(
            self.convolution(
                combined_projection
            )
        )

        return feature_map * attention_weights


# =============================================================================
# CBAM
# =============================================================================

class CBAM(nn.Module):
    """
    Convolutional Block Attention Module.

    CBAM sequentially applies:

        1. Channel Attention
        2. Spatial Attention

    The module preserves the spatial and channel dimensions of the
    input tensor.

    Expected input shape:
        [batch_size, channels, height, width]

    Output shape:
        Same as the input shape.
    """

    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
        spatial_kernel_size: int = 7,
    ) -> None:
        super().__init__()

        self.channel_attention = ChannelAttention(
            channels=channels,
            reduction_ratio=reduction_ratio,
        )

        self.spatial_attention = SpatialAttention(
            kernel_size=spatial_kernel_size,
        )

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply channel attention followed by spatial attention.
        """

        feature_map = self.channel_attention(
            feature_map
        )

        feature_map = self.spatial_attention(
            feature_map
        )

        return feature_map


# =============================================================================
# Squeeze-and-Excitation (SE) Attention
# =============================================================================

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation attention module.

    The module performs channel-wise feature recalibration by:

        1. Squeeze:
           Global average pooling over spatial dimensions.

        2. Excitation:
           A two-layer bottleneck transformation learns channel
           importance weights.

        3. Recalibration:
           The learned channel weights are multiplied with the
           original feature map.

    Expected input shape:
        [batch_size, channels, height, width]

    Output shape:
        Same as the input shape.
    """

    def __init__(
        self,
        channels: int,
        reduction_ratio: int = 16,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError(
                "channels must be greater than zero."
            )

        if reduction_ratio <= 0:
            raise ValueError(
                "reduction_ratio must be greater than zero."
            )

        reduced_channels = max(
            channels // reduction_ratio,
            1,
        )

        self.global_average_pool = (
            nn.AdaptiveAvgPool2d(1)
        )

        self.excitation = nn.Sequential(
            nn.Linear(
                channels,
                reduced_channels,
                bias=False,
            ),
            nn.ReLU(inplace=True),
            nn.Linear(
                reduced_channels,
                channels,
                bias=False,
            ),
            nn.Sigmoid(),
        )

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply SE channel attention to the input feature map.
        """

        batch_size, channels, _, _ = (
            feature_map.shape
        )

        squeezed = self.global_average_pool(
            feature_map
        )

        squeezed = squeezed.view(
            batch_size,
            channels,
        )

        channel_weights = self.excitation(
            squeezed
        )

        channel_weights = channel_weights.view(
            batch_size,
            channels,
            1,
            1,
        )

        return feature_map * channel_weights



# =============================================================================
# Coordinate Attention (CA)
# =============================================================================

class CoordinateAttention(nn.Module):
    """
    Coordinate Attention (Hou, Zhou and Feng, CVPR 2021).

    Unlike SE, the channel weights keep the position along the image
    height and width: the feature map is pooled separately along each
    row and each column, so the module can weight image rows (for
    example distant road regions) differently.

    Steps:
        1. Average pool along width  -> [N, C, H, 1]
           Average pool along height -> [N, C, 1, W]
        2. Concatenate, 1x1 conv to an intermediate size
           max(8, C // 32), BatchNorm, h-swish.
        3. Split again, one 1x1 conv per direction, sigmoid.
        4. Output = input * row weights * column weights.

    Expected input shape:
        [batch_size, channels, height, width]

    Output shape:
        Same as the input shape.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 32,
        min_channels: int = 8,
    ) -> None:
        super().__init__()

        if channels <= 0:
            raise ValueError("channels must be greater than zero.")

        intermediate_channels = max(min_channels, channels // reduction)

        self.reduce = nn.Sequential(
            nn.Conv2d(channels, intermediate_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(intermediate_channels),
            nn.Hardswish(),
        )

        self.height_conv = nn.Conv2d(
            intermediate_channels, channels, kernel_size=1
        )
        self.width_conv = nn.Conv2d(
            intermediate_channels, channels, kernel_size=1
        )

    def forward(
        self,
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply coordinate attention to the input feature map.
        """

        _, _, height, width = feature_map.shape

        # [N, C, H, 1]: average over each row (along width)
        pooled_height = feature_map.mean(dim=3, keepdim=True)

        # [N, C, W, 1]: average over each column (along height)
        pooled_width = feature_map.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)

        combined = torch.cat([pooled_height, pooled_width], dim=2)
        combined = self.reduce(combined)

        reduced_height, reduced_width = torch.split(
            combined, [height, width], dim=2
        )

        height_weights = torch.sigmoid(self.height_conv(reduced_height))
        width_weights = torch.sigmoid(
            self.width_conv(reduced_width.permute(0, 1, 3, 2))
        )

        return feature_map * height_weights * width_weights