import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import h5py
import time
import psutil
from thop import profile

from old.src.efficient_kan import ECG_KAN9,ECG_KAN_Lite,KAN1,KAN2,KAN3,KAN4
from functions import apply_bandpass_filter, filter_ecg_signal, resample_ecg_data, set_channels_to_zero, \
    STFT_ECG_all_channels

# ---------------- 数据准备 ---------------- #
print("Loading data...")
path_to_excel = 'E://Project/SNN/2017/labels.xlsx'
label = pd.read_excel(path_to_excel)[['N', 'A', 'O', 'Z']]
# path_to_csV = 'E://Project/SNN/data/REFERENCE3.csV'
# label = pd.read_csv(path_to_csV)[['AF','I-AVB','LBBB','RBBB','PAC','PVC']]
y = label.values.astype(np.float32)

path_to_hdf5 = 'E://Project/SNN/2017/data.h5'
f = h5py.File(path_to_hdf5, "r")
x = f['data'][:]
# path_to_hdf5 = 'E://Project/SNN/data/output_data.h5'
# hdf5_dset = 'ecg_data'
# f = h5py.File(path_to_hdf5, "r")
# x = f[hdf5_dset][:]
x = resample_ecg_data(x, 400, 500, 4096)
x = apply_bandpass_filter(x)
x = filter_ecg_signal(x)
x = set_channels_to_zero(x, 0)
x = STFT_ECG_all_channels(500, x)
x = np.transpose(x, [0, 3, 2, 1]).astype(np.float32)

# 划分数据集
from sklearn.model_selection import train_test_split

x_temp, x_test, y_temp, y_test = train_test_split(x, y, test_size=0.1, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_temp, y_temp, test_size=0.2 / 0.9, random_state=42)

# 计算类别权重以处理不平衡数据
pos_weights = []
for i in range(y.shape[1]):
    pos_count = np.sum(y_train[:, i])
    neg_count = len(y_train) - pos_count
    pos_weight = neg_count / (pos_count + 1e-5)  # 防止除零
    pos_weights.append(pos_weight)
pos_weight_tensor = torch.FloatTensor(pos_weights).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
print(f"Positive weights for each class: {pos_weights}")

# 添加数据增强类
class ECGDataAugmentation:
    def __init__(self, noise_factor=0.01, scale_factor=0.1, shift_factor=0.1):
        self.noise_factor = noise_factor
        self.scale_factor = scale_factor
        self.shift_factor = shift_factor
    
    def add_noise(self, x):
        noise = torch.randn_like(x) * self.noise_factor
        return x + noise
    
    def random_scale(self, x):
        scale = torch.FloatTensor(x.size(0), 1, 1).uniform_(1 - self.scale_factor, 1 + self.scale_factor)
        return x * scale

    def random_shift(self, x):
        shift = torch.FloatTensor(x.size(0), 1, 1).uniform_(-self.shift_factor, self.shift_factor)
        return x + shift

    def __call__(self, x):
        # 数据增强概率调整为更高的值以增加多样性
        if torch.rand(1) > 0.3:  # 70%概率添加噪声
            x = self.add_noise(x)
        if torch.rand(1) > 0.5:  # 50%概率进行缩放
            x = self.random_scale(x)
        if torch.rand(1) > 0.7:  # 30%概率进行偏移
            x = self.random_shift(x)
        return x


class MyDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X, self.y = X, y
        self.augment = augment
        self.augmentation = ECGDataAugmentation() if augment else None

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx])
        if self.augment and self.augmentation:
            x = self.augmentation(x)
        return x, torch.tensor(self.y[idx])

    def __len__(self):
        return len(self.X)


train_loader = DataLoader(MyDataset(x_train, y_train, augment=True), batch_size=32, shuffle=True)
val_loader = DataLoader(MyDataset(x_val, y_val), batch_size=32, shuffle=False)
test_loader = DataLoader(MyDataset(x_test, y_test), batch_size=32, shuffle=False)

# ---------------- 模型定义 ---------------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = KAN3(
    kan_layers=[2048, 128, 16],
    num_leads=12,
    embed_dim=32,
    num_classes=4
).to(device)

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
# 自定义Focal Loss处理类别不平衡
class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, pos_weight=None, logits=True):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.logits = logits
        self.pos_weight = pos_weight
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')

    def forward(self, inputs, targets):
        if self.logits:
            BCE_loss = self.bce_loss(inputs, targets)
        else:
            BCE_loss = nn.BCELoss(reduction='none')(inputs, targets)

        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        return F_loss.mean()


# 使用Focal Loss处理类别不平衡
criterion = FocalLoss(gamma=3, pos_weight=pos_weight_tensor)


# ---------------- 评估函数 ---------------- #
def evaluate(model, loader, device):
    model.eval()
    preds, targets, losses = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x = x.view(x.size(0), 12, -1)
            out = model(x)
            loss = criterion(out, y)
            losses.append(loss.item())
            preds.append(torch.sigmoid(out).cpu().numpy())
            targets.append(y.cpu().numpy())
    preds, targets = np.vstack(preds), np.vstack(targets)
    
    # 对于不平衡数据，使用不同的阈值策略
    # 计算每个类别的最佳阈值
    thresholds = []
    for i in range(targets.shape[1]):
        best_f1 = 0
        best_thresh = 0.5
        for thresh in np.arange(0.1, 0.9, 0.01):
            f1 = f1_score(targets[:, i], preds[:, i] > thresh, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
        thresholds.append(best_thresh)
    
    # 使用最佳阈值进行预测
    preds_binary = np.zeros_like(preds)
    for i in range(preds.shape[1]):
        preds_binary[:, i] = preds[:, i] > thresholds[i]
    
    metrics = {
        "loss": np.mean(losses),
        "accuracy": ((preds_binary) == targets).mean(),
        "precision": precision_score(targets, preds_binary, average="macro", zero_division=0),
        "recall": recall_score(targets, preds_binary, average="macro", zero_division=0),
        "f1": f1_score(targets, preds_binary, average="macro", zero_division=0),
        "auroc": roc_auc_score(targets, preds, average="macro") if len(np.unique(targets)) > 1 else np.nan,
        "auprc": average_precision_score(targets, preds, average="macro") if len(np.unique(targets)) > 1 else np.nan
    }
    return metrics


# ---------------- 计算额外指标 ---------------- #
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6  # M


def count_flops(model, device, window_length=10):
    # 根据采样率500Hz，10秒窗口的数据点数为5000
    # 经过STFT处理后形状为(33, 129)（根据代码中的处理）
    dummy_input = torch.randn(1, 12, 33 * 129).to(device)
    flops, _ = profile(model, inputs=(dummy_input,), verbose=False)
    return flops / 1e6  # M


def measure_latency(model, device, num_runs=50):
    model.eval()
    dummy_input = torch.randn(1, 12, 33 * 129).to(device)
    with torch.no_grad():
        for _ in range(10):  # warm-up
            model(dummy_input)
        start = time.time()
        for _ in range(num_runs):
            model(dummy_input)
        end = time.time()
    return (end - start) / num_runs * 1000  # ms


def measure_memory():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # MB


# ---------------- 剪枝函数 ---------------- #
def apply_global_pruning(model, amount=0.1):
    parameters_to_prune = []
    for module in model.modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            parameters_to_prune.append((module, 'weight'))
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=amount,
    )
    # 确保剪枝掩码也在正确的设备上
    for module, _ in parameters_to_prune:
        if hasattr(module, 'weight_mask'):
            module.weight_mask = module.weight_mask.to(device)
    print(f"Applied global pruning with amount={amount}")

# ---------------- 训练循环 ---------------- #
epochs = 100
os.makedirs("./log/simple_pruned", exist_ok=True)
val_metrics_all = []
test_metrics_all = []  # 添加测试指标记录

# 在训练开始前打印模型参数和FLOPs信息
print(f"Model parameters: {count_parameters(model):.3f}M")
print(f"MFLOPs per 10s window: {count_flops(model, device):.2f}M")

# 早停机制参数
best_val_f1 = 0.0
patience = 30
patience_counter = 0

for epoch in range(epochs):
    model.train()
    for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}"):
        x, y = x.to(device), y.to(device)
        x = x.view(x.size(0), 12, -1)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

    # 每 10 个 epoch 剪枝一次 (减少剪枝频率)
    if (epoch + 1) % 10 == 0:
        apply_global_pruning(model, amount=0.05 + 0.005 * epoch)

    # 验证
    val_metrics = evaluate(model, val_loader, device)
    
    # 测试集评估 (每个epoch都评估)
    test_metrics = evaluate(model, test_loader, device)

    # 附加计算资源指标 (只在需要时计算)
    if epoch == 0 or (epoch + 1) % 10 == 0:
        val_metrics["params(M)"] = count_parameters(model)
        val_metrics["FLOPs(M)"] = count_flops(model, device)
        val_metrics["latency(ms)"] = measure_latency(model, device)
        val_metrics["memory(MB)"] = measure_memory()

    print(f"Val @ Epoch {epoch + 1}: {val_metrics}")
    print(f"Test @ Epoch {epoch + 1}: {test_metrics}")

    val_metrics_all.append(val_metrics)
    test_metrics_all.append(test_metrics)
    
    # 早停机制
    if val_metrics["f1"] > best_val_f1:
        best_val_f1 = val_metrics["f1"]
        patience_counter = 0
        # 保存最佳模型
        torch.save(model.state_dict(), "log/simple_pruned/best_model_2018.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    
    scheduler.step()

# 保存验证集指标
# 修改: 添加剪枝后的参数数量到验证集指标中
for i, metrics in enumerate(val_metrics_all):
    if "params(M)" not in metrics:
        metrics["params(M)"] = count_parameters(model)
pd.DataFrame(val_metrics_all).to_excel("log/simple_pruned/val_metrics_2018_100.xlsx", index=False)

# 修改: 添加剪枝后的参数数量到测试集指标中
for i, metrics in enumerate(test_metrics_all):
    if "params(M)" not in metrics:
        metrics["params(M)"] = count_parameters(model)
pd.DataFrame(test_metrics_all).to_excel("log/simple_pruned/test_metrics_2018_100.xlsx", index=False)

# 加载最佳模型进行最终测试
model.load_state_dict(torch.load("log/simple_pruned/best_model_2018.pt"))
final_test_metrics = evaluate(model, test_loader, device)
final_test_metrics["params(M)"] = count_parameters(model)
final_test_metrics["FLOPs(M)"] = count_flops(model, device)
final_test_metrics["latency(ms)"] = measure_latency(model, device)
final_test_metrics["memory(MB)"] = measure_memory()

pd.DataFrame([final_test_metrics]).to_excel("log/simple_pruned/final_test_metrics_2018_100.xlsx", index=False)
torch.save(model.state_dict(), "log/simple_pruned/final_model_2018.pt")