"""三次下采样的 U-Net。各组先构造相同的主干，再构造注意力。"""
# 用 nn 定义带参数的网络层，池化和损失计算直接调用 functional 接口。
import torch
from torch import nn
from torch.nn import functional as F

# 每组固定结构和 BCE 权重，剩余权重分给软 Dice 损失。
GROUPS = {"A": ("none", 1.), "B": ("none", 0.), "C": ("none", .5),
          "D": ("channel", .5), "E": ("spatial", .5), "F": ("cbam", .5)}


# 双卷积块接收 a 个输入通道，输出 b 个通道，供编码器、瓶颈和解码器复用。
def conv(a, b):
    """连续两次 3×3 卷积，保持输入的空间大小。"""
    # 两次卷积均使用一圈零填充。卷积后接批归一化，因此省去卷积偏置。
    return nn.Sequential(
        # 第一层将 a 个通道映射到 b 个通道，第二层保持 b 个通道并进一步提取邻域特征。
        nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
        nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


# 按实验模式创建门控分支。模式为 none 时不创建任何分支，前向传播直接返回输入。
class Attention(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        # 通道分支的均值和最大值描述符共享同一个两层网络。
        if mode in ("channel", "cbam"):
            # 先把通道数压缩至原来的约 1/16 且至少保留 4 个，再用第二个 1×1 卷积恢复到原通道数。
            hidden = max(4, channels // 16)
            self.channel = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(True),
                                         nn.Conv2d(hidden, channels, 1))
        # 空间分支将两张统计图映射为一张权重分数图，7×7 卷积配合填充 3 保持高宽不变。
        if mode in ("spatial", "cbam"):
            self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    # 输入采用 N×C×H×W 排列，依次表示批量、通道数、高和宽。
    def forward(self, x):
        if hasattr(self, "channel"):
            # 在高、宽两维上分别求均值和最大值，两种描述符经共享网络后均为 N×C×1×1。
            avg = self.channel(x.mean((2, 3), keepdim=True))
            high = self.channel(x.amax((2, 3), keepdim=True))
            # 两路分数相加再经 Sigmoid，得到每个通道的权重，在该通道的所有空间位置上共用。
            x = x * (avg + high).sigmoid()
        # 完整 CBAM 先做通道加权，再做空间加权。
        if hasattr(self, "spatial"):
            # 沿通道维拼接均值图与最大值图，生成 N×1×H×W 的权重，对各通道的同一位置同步加权。
            feat = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
            x = x * self.spatial(feat).sigmoid()
        return x


# 三个编码层与三个解码层按分辨率一一对应，所有实验组共用相同的主干结构。
class UNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        # 编码通道数逐级翻倍。输入为 384×384 时，第三次池化后瓶颈输出为 256×48×48。
        widths = (32, 64, 128)
        self.encoder = nn.ModuleList([conv(3, 32), conv(32, 64), conv(64, 128)])
        self.center = conv(128, 256)
        # 解码阶段逐级上采样，再与同尺度的跳跃连接拼接。
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*c, c, 2, 2) for c in reversed(widths))
        self.decoder = nn.ModuleList(conv(2*c, c) for c in reversed(widths))
        # 分割头将 32 个通道压缩为单通道分数图。三个门控按从深到浅的顺序独立创建。
        self.head = nn.Conv2d(32, 1, 1)
        self.gates = nn.ModuleList(Attention(c, mode) for c in reversed(widths))

    # 按浅到深的顺序保存各级池化前的特征，供解码器恢复边缘和局部细节。
    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
            # 每次最大池化把高宽各缩小一半，三次池化后在最低分辨率上进行双卷积。
            x = F.max_pool2d(x, 2)
        x = self.center(x)
        # 门控只作用于跳跃连接，编码器的下采样路径不变。
        for up, gate, dec in zip(self.up, self.gates, self.decoder):
            # 弹出与上采样结果同尺度的特征，两路各有 c 个通道，拼接后用双卷积将 2c 压回 c。
            x = dec(torch.cat([up(x), gate(skips.pop())], dim=1))
        # 输出未经过 Sigmoid 的分数，便于训练时直接计算数值稳定的二元交叉熵。
        return self.head(x)


# alpha 控制像素级交叉熵的权重，区域重叠损失的权重为 1−alpha。
def objective(logits, target, alpha):
    """用 float32 计算逐图软 Dice，防止半精度像素求和溢出。"""
    logits = logits.float()
    # 交叉熵直接接收原始分数。计算软 Dice 时保留批量维，将每张图展开并转为前景概率。
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p, y = logits.flatten(1).sigmoid(), target.flatten(1)
    # 分子为两倍的软交集，分母为预测与标注的前景总量之和。先逐图算 Dice，再对批次取均值。
    dice = (2 * (p*y).sum(1) + 1e-6) / (p.sum(1) + y.sum(1) + 1e-6)
    return alpha*bce + (1-alpha)*(1-dice.mean())