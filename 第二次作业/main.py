import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torch.utils.data import Dataset

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']

# ══════════════════════════════════════════
#  基本设置
# ══════════════════════════════════════════
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备：{device}')

TRAIN_PATH = r'D:\degree\python\神经网络及其应用\第二次作业\train_32x32.mat'
TEST_PATH = r'D:\degree\python\神经网络及其应用\第二次作业\test_32x32.mat'

# ══════════════════════════════════════════
#  读取数据集
# ══════════════════════════════════════════
print('\n── 读取数据集 ──')


def load_svhn(path):
    data = sio.loadmat(path)
    X = data['X'].astype(np.float32)
    X = np.transpose(X, (3, 2, 0, 1))  # (32,32,3,N) → (N,3,32,32)
    y = data['y'].flatten().astype(np.int64)
    y[y == 10] = 0  # SVHN中0被标记为10，改回0
    return X, y


X_train, y_train = load_svhn(TRAIN_PATH)
X_test, y_test = load_svhn(TEST_PATH)
print(f'训练集大小：{X_train.shape}')
print(f'测试集大小：{X_test.shape}')

# ══════════════════════════════════════════
#  数据预处理
# ══════════════════════════════════════════
print('\n── 数据预处理 ──')

# 归一化：像素值从[0,255]缩放到[0,1]
X_train = X_train / 255.0
X_test = X_test / 255.0

# 标准化：每个通道减均值除标准差
mean = X_train.mean(axis=(0, 2, 3))
std = X_train.std(axis=(0, 2, 3))
X_train = (X_train - mean[None, :, None, None]) / std[None, :, None, None]
X_test = (X_test - mean[None, :, None, None]) / std[None, :, None, None]
print(f'各通道均值：{mean.round(4)}')
print(f'各通道标准差：{std.round(4)}')

class SVHNDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, augment=False):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            # 只用随机裁剪，不用颜色抖动
            x = transforms.functional.pad(x, 4)           # 先padding
            i, j, h, w = transforms.RandomCrop.get_params(
                x, output_size=(32, 32))
            x = transforms.functional.crop(x, i, j, h, w) # 再裁剪
            if torch.rand(1) > 0.5:
                x = transforms.functional.hflip(x)        # 随机水平翻转
        return x, self.y[idx]

# DataLoader
train_loader = DataLoader(SVHNDataset(X_train, y_train, augment=True),
                          batch_size=128, shuffle=True, num_workers=0)
test_loader  = DataLoader(SVHNDataset(X_test, y_test, augment=False),
                          batch_size=256, shuffle=False, num_workers=0)
print(f'训练集批次数：{len(train_loader)}')
print(f'测试集批次数：{len(test_loader)}')


# ══════════════════════════════════════════
#  可视化样本
# ══════════════════════════════════════════
def denormalize(img, mean, std):
    img = img * std[:, None, None] + mean[:, None, None]
    return np.clip(img, 0, 1)


fig, axes = plt.subplots(2, 10, figsize=(15, 3))
for i in range(20):
    ax = axes[i // 10][i % 10]
    img = denormalize(X_train[i], mean, std)
    img = np.transpose(img, (1, 2, 0))
    ax.imshow(img)
    ax.set_title(str(y_train[i]))
    ax.axis('off')
plt.suptitle('训练集样本示例')
plt.tight_layout()
plt.savefig('samples.png', dpi=150)
plt.close()
print('\n样本图已保存：samples.png')


# ══════════════════════════════════════════
#  定义残差块 + CNN网络
# ══════════════════════════════════════════

class ResidualBlock(nn.Module):
    """
    残差块（ResNet核心结构）：

    普通CNN：output = F(x)
    残差块：output = F(x) + x  ← 把输入x直接加到输出上

    好处：即使F(x)的梯度很小，梯度还可以通过x直接传回，
         解决深层网络梯度消失问题，让网络训练更稳定。

    结构：
    x ──→ Conv → BN → ReLU → Conv → BN ──→ + ──→ ReLU
    │                                        ↑
    └────────────── shortcut ────────────────┘

    当输入和输出通道数不同时，shortcut用1×1卷积调整维度。
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # 主路径：两个卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # shortcut路径：当通道数或尺寸不匹配时，用1×1卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 主路径
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 残差连接：主路径输出 + shortcut
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class CNNWithResNet(nn.Module):
    """
    CNN + ResNet升级版网络结构：

    输入 (N, 3, 32, 32)
      ↓
    初始卷积层：快速提取基础特征，32×32 → 32×32
      ↓
    残差层1：2个残差块，通道32→64，32×32 → 16×16（stride=2下采样）
      ↓
    残差层2：2个残差块，通道64→128，16×16 → 8×8（stride=2下采样）
      ↓
    残差层3：2个残差块，通道128→256，8×8 → 4×4（stride=2下采样）
      ↓
    全局平均池化：4×4 → 1×1（大幅减少参数）
      ↓
    全连接分类：256 → 10类
    """

    def __init__(self):
        super(CNNWithResNet, self).__init__()

        # 初始卷积层：普通CNN卷积块，提取低级特征
        self.init_conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # 残差层1：32→64通道，stride=2使特征图从32×32变为16×16
        self.layer1 = nn.Sequential(
            ResidualBlock(32, 64, stride=2),  # 下采样，通道升维
            nn.Dropout2d(0.1),
            ResidualBlock(64, 64, stride=1),  # 保持尺寸，加深特征提取
        )

        # 残差层2：64→128通道，stride=2使特征图从16×16变为8×8
        self.layer2 = nn.Sequential(
            ResidualBlock(64, 128, stride=2),
            nn.Dropout2d(0.1),
            ResidualBlock(128, 128, stride=1),
        )

        # 残差层3：128→256通道，stride=2使特征图从8×8变为4×4
        self.layer3 = nn.Sequential(

            ResidualBlock(128, 256, stride=2),
            nn.Dropout2d(0.1),
            ResidualBlock(256, 256, stride=1),
        )

        # 全局平均池化：把4×4的特征图压缩成1×1
        # 相比直接Flatten，大幅减少参数量，同时有正则化效果
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # Dropout防止过拟合
        self.dropout = nn.Dropout(0.5)

        # 全连接分类层：256→10类
        self.fc = nn.Linear(256, 10)

    def forward(self, x):
        x = self.init_conv(x)  # 初始卷积
        x = self.layer1(x)  # 残差层1
        x = self.layer2(x)  # 残差层2
        x = self.layer3(x)  # 残差层3
        x = self.global_avg_pool(x)  # 全局平均池化
        x = x.view(x.size(0), -1)  # 展平：(N,256,1,1) → (N,256)
        x = self.dropout(x)
        x = self.fc(x)  # 分类
        return x


torch.manual_seed(42)
model = CNNWithResNet().to(device)
print('\n模型结构：')
print(model)
print(f'\n模型参数总数：{sum(p.numel() for p in model.parameters()):,}')

# ══════════════════════════════════════════
#  定义损失函数和优化器
# ══════════════════════════════════════════

criterion = nn.CrossEntropyLoss()  # 交叉熵损失，适合多分类任务
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-3)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

# ══════════════════════════════════════════
#  训练循环
# ══════════════════════════════════════════
print('\n── 开始训练 ──')

epochs = 40
train_losses, test_losses = [], []
train_accs, test_accs = [], []

for epoch in range(epochs):

    # 训练阶段
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
        correct += (output.argmax(dim=1) == y_batch).sum().item()
        total += len(y_batch)
    train_losses.append(total_loss / total)
    train_accs.append(correct / total)

    # 测试阶段
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            output = model(X_batch)
            loss = criterion(output, y_batch)
            total_loss += loss.item() * len(X_batch)
            correct += (output.argmax(dim=1) == y_batch).sum().item()
            total += len(y_batch)
    test_losses.append(total_loss / total)
    test_accs.append(correct / total)

    scheduler.step()

    print(f'Epoch {epoch + 1:2d}/{epochs} | '
          f'训练Loss: {train_losses[-1]:.4f} | 训练Acc: {train_accs[-1] * 100:.2f}% | '
          f'测试Loss: {test_losses[-1]:.4f} | 测试Acc: {test_accs[-1] * 100:.2f}% | '
          f'学习率: {scheduler.get_last_lr()[0]:.6f}')

# ══════════════════════════════════════════
#  结果可视化
# ══════════════════════════════════════════
print('\n── 保存结果图 ──')

# Loss曲线
plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs + 1), train_losses, label='训练Loss', color='blue')
plt.plot(range(1, epochs + 1), test_losses, label='测试Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('CNN+ResNet 训练Loss与测试Loss曲线')
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
plt.close()
print('图已保存：loss_curve.png')

# 准确率曲线
plt.figure(figsize=(8, 4))
plt.plot(range(1, epochs + 1), [a * 100 for a in train_accs], label='训练准确率', color='blue')
plt.plot(range(1, epochs + 1), [a * 100 for a in test_accs], label='测试准确率', color='orange')
plt.xlabel('Epoch')
plt.ylabel('准确率 (%)')
plt.title('CNN+ResNet 训练准确率与测试准确率曲线')
plt.legend()
plt.tight_layout()
plt.savefig('accuracy_curve.png', dpi=150)
plt.close()
print('图已保存：accuracy_curve.png')

# 最终结果
print('\n' + '=' * 50)
print(f'最终测试准确率：{test_accs[-1] * 100:.2f}%')
print(f'最高测试准确率：{max(test_accs) * 100:.2f}%')
print('=' * 50)

# 保存模型
torch.save(model.state_dict(), 'cnn_resnet_svhn.pth')
print('模型已保存：cnn_resnet_svhn.pth')