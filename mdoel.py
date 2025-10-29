import torch.nn as nn
import torch.nn.functional as F
import torch
import math

class attention2d(nn.Module):
    def __init__(self, in_planes, K):
        super(attention2d, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, K, kernel_size=1)
        self.fc2 = nn.Conv2d(K, K, kernel_size=1)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        x = self.avgpool(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = x.view(x.size(0), -1)
        return F.softmax(x, dim=1)

class Dynamic_conv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, K=4):
        super(Dynamic_conv2d, self).__init__()
        assert in_planes % groups == 0
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias_flag = bias
        self.K = K
        self.attention = attention2d(in_planes, K)

        self.weight = nn.Parameter(
            torch.Tensor(K, out_planes, in_planes // groups, kernel_size, kernel_size)
        )
        if self.bias_flag:
            self.bias = nn.Parameter(torch.Tensor(K, out_planes))
        else:
            self.bias = None

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_flag:
            fan_in = in_planes * kernel_size * kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        softmax_attention = self.attention(x)  # (batch_size, K)
        batch_size, in_planes, height, width = x.size()

        x = x.view(1, -1, height, width)  # (1, batch_size * in_planes, H, W)

        weight = self.weight.view(self.K, -1)  # (K, weight_size)

        aggregate_weight = torch.mm(softmax_attention, weight)  # (batch_size, weight_size)
        aggregate_weight = aggregate_weight.view(
            batch_size * self.out_planes,
            self.in_planes // self.groups,
            self.kernel_size,
            self.kernel_size
        )

        if self.bias_flag and self.bias is not None:
            bias = self.bias.view(self.K, -1)  # (K, out_planes)
            aggregate_bias = torch.mm(softmax_attention, bias).view(-1)
        else:
            aggregate_bias = None

        output = F.conv2d(
            x,
            weight=aggregate_weight,
            bias=aggregate_bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups * batch_size
        )

        output = output.view(batch_size, self.out_planes, output.size(-2), output.size(-1))
        return output

class DynamicConvTranspose2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=2, padding=1, output_padding=0, bias=True, K=4):
        super(DynamicConvTranspose2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias_flag = bias
        self.K = K

        self.attention = attention2d(in_channels, K)

        self.weight = nn.Parameter(
            torch.Tensor(K, in_channels, out_channels, kernel_size, kernel_size)
        )
        if self.bias_flag:
            self.bias = nn.Parameter(torch.Tensor(K, out_channels))
        else:
            self.bias = None

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias_flag:
            fan_in = in_channels * kernel_size * kernel_size
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        softmax_attention = self.attention(x)  # (batch_size, K)
        batch_size, in_channels, height, width = x.size()

        x = x.view(1, -1, height, width)  # (1, batch_size * in_channels, H, W)

        # 调整卷积核形状
        weight = self.weight.view(self.K, -1)  # (K, weight_size)

        aggregate_weight = torch.mm(softmax_attention, weight)  # (batch_size, weight_size)
        aggregate_weight = aggregate_weight.view(
            batch_size * self.in_channels,
            self.out_channels,
            self.kernel_size,
            self.kernel_size
        )

        if self.bias_flag and self.bias is not None:
            bias = self.bias.view(self.K, -1)  # (K, out_channels)
            aggregate_bias = torch.mm(softmax_attention, bias).view(-1)
        else:
            aggregate_bias = None

        # conv T
        output = F.conv_transpose2d(
            x,
            weight=aggregate_weight,
            bias=aggregate_bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            groups=batch_size
        )

        # input same size
        output = output.view(batch_size, self.out_channels, output.size(-2), output.size(-1))
        return output

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()

        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.block(x)


class GeneratorResNet(nn.Module):
    def __init__(self, input_shape=1, num_residual_blocks=9):
        super(GeneratorResNet, self).__init__()

        channels = input_shape
        # Initial convolution block
        out_features = 64
        conv = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels, out_features, 7),
            nn.InstanceNorm2d(out_features),
            nn.ReLU(inplace=True),
        ]
        in_features = out_features
        self.conv = nn.Sequential(*conv)

        downsample_layers = []
        for _ in range(2):
            out_features *= 2
            downsample_layers += [
                Dynamic_conv2d(
                    in_planes=in_features,
                    out_planes=out_features,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False,
                    K=12
                ),
                # nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
        self.downsample = nn.Sequential(*downsample_layers)

        # RBs
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(in_features) for _ in range(num_residual_blocks)
        ])

        # Upsampling
        upsample_layers = []
        for _ in range(2):
            out_features //= 2
            upsample_layers+= [
                # nn.Upsample(scale_factor=2),
                DynamicConvTranspose2d(
                    in_channels=in_features,
                    out_channels=out_features,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    bias=False,
                    K=12
                ),
                # nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True),
            ]
            in_features = out_features
        self.upsample = nn.Sequential(*upsample_layers)

        # Output layer
        final_conv = [nn.ReflectionPad2d(3), nn.Conv2d(out_features, channels, 7), nn.Tanh()]
        self.final_conv = nn.Sequential(*final_conv)


    def forward(self, x):
        x = self.conv(x)
        x = self.downsample(x)
        residual_output = x
        for i, residual_block in enumerate(self.residual_blocks):
            if i == 0:
                residual_output = residual_block(residual_output)
            else:
                residual_output = residual_block(residual_output) + x
        x = self.upsample(residual_output)
        output = self.final_conv(x)
        return output


##############################
#        Discriminator
##############################

class Discriminator(nn.Module):
    def __init__(self, input_shape=1):
        super(Discriminator, self).__init__()

        channels = input_shape

        def discriminator_block(in_filters, out_filters, normalize=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, img):
        return self.model(img)












