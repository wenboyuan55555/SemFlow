import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import os
from joblib import dump
import random
from torch.optim import AdamW
from sklearn.preprocessing import StandardScaler
import torch.nn.functional as F
from scipy.stats import pearsonr

# 设置环境变量
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

def load_data(sequence_length=168):
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)

    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    assert len(time_steps) == sequence_length

    grid_ids = np.arange(raw_inflow.shape[0])
    np.random.shuffle(grid_ids)
    train_size = int(0.7 * len(grid_ids))
    val_size = int(0.15 * len(grid_ids))
    
    train_ids = grid_ids[:train_size]
    val_ids = grid_ids[train_size:train_size+val_size]
    test_ids = grid_ids[train_size+val_size:]

    inflow_scaler = StandardScaler()
    inflow_scaler.fit(raw_inflow[train_ids].reshape(-1, 1))
    
    poi_scaler = StandardScaler()
    poi_scaler.fit(raw_poi[train_ids])

    norm_inflow = inflow_scaler.transform(raw_inflow.reshape(-1, 1)).reshape(raw_inflow.shape)
    norm_poi = poi_scaler.transform(raw_poi)

    train_dataset = TimeSeriesDataset(
        time_steps, norm_inflow[train_ids], norm_poi[train_ids], train_ids, sequence_length
    )
    val_dataset = TimeSeriesDataset(
        time_steps, norm_inflow[val_ids], norm_poi[val_ids], val_ids, sequence_length
    )
    test_dataset = TimeSeriesDataset(
        time_steps, norm_inflow[test_ids], norm_poi[test_ids], test_ids, sequence_length
    )
    
    return train_dataset, val_dataset, test_dataset, inflow_scaler, poi_scaler

def encode_time_steps(time_steps):
    features = []
    prev_values = []
    for i, ts in enumerate(time_steps):
        date_str = str(int(ts)).zfill(6)
        month = int(date_str[:2])
        day = int(date_str[2:4])
        hour = int(date_str[4:6])
        
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)
        day_sin = np.sin(2 * np.pi * day / 31)
        day_cos = np.cos(2 * np.pi * day / 31)
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        weekday = day % 7
        weekday_sin = np.sin(2 * np.pi * weekday / 7)
        weekday_cos = np.cos(2 * np.pi * weekday / 7)
        is_weekend = 1.0 if weekday >= 5 else 0.0
        is_peak_hour = 1.0 if (hour >= 7 and hour <= 9) or (hour >= 17 and hour <= 19) else 0.0
        
        features.append([
            month_sin, month_cos, 
            day_sin, day_cos, 
            hour_sin, hour_cos, 
            weekday_sin, weekday_cos,
            is_weekend, is_peak_hour
        ])
        
        # 初始化差分变量
        diff1 = 0.0
        trend_change = 0.0

        # 计算波动特征
        if i >= 1:  # 当有至少一个前值时计算一阶差分
            diff1 = ts - prev_values[-1]
            
            if i >= 2:  # 当有至少两个前值时计算二阶差分
                diff2 = prev_values[-1] - prev_values[-2]
                trend_change = float(np.sign(diff1) != np.sign(diff2))

        # 添加特征时确保变量已定义
        features[-1].extend([
            diff1,  # 直接使用已初始化的变量
            trend_change
        ])
        prev_values.append(ts)
        
    return np.array(features, dtype=np.float32)

class TimeSeriesDataset(Dataset):
    def __init__(self, time_steps, inflow_data, poi_data, grid_ids, sequence_length=168):
        self.time_steps = time_steps
        self.time_features = encode_time_steps(time_steps)
        self.inflow_data = inflow_data
        self.poi_data = poi_data
        self.grid_ids = grid_ids
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.grid_ids)

    def __getitem__(self, idx):
        grid_idx = idx
        grid_id = self.grid_ids[grid_idx]
        grid_inflow = self.inflow_data[grid_idx]
        grid_poi = self.poi_data[grid_idx]
        
        return {
            "grid_id": torch.tensor(grid_id, dtype=torch.long),
            "time_features": torch.tensor(self.time_features, dtype=torch.float32),
            "poi": torch.tensor(grid_poi, dtype=torch.float32),
            "target_inflow": torch.tensor(grid_inflow, dtype=torch.float32)
        }

# 图卷积层
class GraphConvolution(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GraphConvolution, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = nn.Parameter(torch.FloatTensor(in_channels, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        
    def forward(self, x, adj):
        # x: [batch, seq_len, num_nodes, in_channels]
        # adj: [batch, num_nodes, num_nodes]
        batch_size, seq_len, num_nodes, _ = x.size()
        
        # 重塑以便于处理
        x = x.view(batch_size * seq_len, num_nodes, self.in_channels)
        
        # 计算图卷积
        support = torch.matmul(x, self.weight)  # [batch*seq_len, num_nodes, out_channels]
        
        # 扩展邻接矩阵以匹配批次大小
        adj_expanded = adj.unsqueeze(1).expand(batch_size, seq_len, num_nodes, num_nodes)
        adj_expanded = adj_expanded.reshape(batch_size * seq_len, num_nodes, num_nodes)
        
        # 图卷积操作
        output = torch.matmul(adj_expanded, support) + self.bias
        
        # 重塑回原始尺寸
        output = output.view(batch_size, seq_len, num_nodes, self.out_channels)
        
        return output

# 时间卷积模块 (TCN)
class TemporalConvModule(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(TemporalConvModule, self).__init__()
        self.tcn = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, (kernel_size, 1), padding=(kernel_size//2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, (kernel_size, 1), padding=(kernel_size//2, 0)),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        
    def forward(self, x):
        # x: [batch, seq_len, num_nodes, channels]
        # 转换为卷积输入格式
        x = x.permute(0, 3, 1, 2)  # [batch, channels, seq_len, num_nodes]
        x = self.tcn(x)
        # 转换回原始格式
        x = x.permute(0, 2, 3, 1)  # [batch, seq_len, num_nodes, channels]
        return x

# ST-卷积块
class STConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(STConvBlock, self).__init__()
        self.temporal_conv1 = TemporalConvModule(in_channels, out_channels, kernel_size)
        self.graph_conv = GraphConvolution(out_channels, out_channels)
        self.temporal_conv2 = TemporalConvModule(out_channels, out_channels, kernel_size)
        self.norm = nn.LayerNorm([out_channels])
        self.residual_conv = nn.Conv2d(in_channels, out_channels, (1, 1)) if in_channels != out_channels else None
        
    def forward(self, x, adj):
        # x: [batch, seq_len, num_nodes, in_channels]
        # adj: [batch, num_nodes, num_nodes]
        residual = x
        
        # 第一个时间卷积
        out = self.temporal_conv1(x)
        
        # 图卷积
        out = self.graph_conv(out, adj)
        
        # 第二个时间卷积
        out = self.temporal_conv2(out)
        
        # 残差连接
        if self.residual_conv is not None:
            # 转换格式以适应残差连接
            residual = residual.permute(0, 3, 1, 2)  # [batch, in_channels, seq_len, num_nodes]
            residual = self.residual_conv(residual)
            residual = residual.permute(0, 2, 3, 1)  # [batch, seq_len, num_nodes, out_channels]
        
        out = out + residual
        
        # 归一化
        batch_size, seq_len, num_nodes, _ = out.size()
        out = out.view(batch_size * seq_len * num_nodes, -1)
        out = self.norm(out)
        out = out.view(batch_size, seq_len, num_nodes, -1)
        
        return out

# POI编码器
class POIEncoder(nn.Module):
    def __init__(self, poi_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(poi_dim, hidden_dim*2)
        self.act1 = nn.GELU()
        self.norm1 = nn.LayerNorm(hidden_dim*2)
        self.drop1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim*2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
    def forward(self, poi_feat):
        x = self.fc1(poi_feat)
        x = self.act1(x)
        x = self.norm1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        return self.norm2(x)

# 网格嵌入
class GridEmbedding(nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

# 构建图结构
def build_graph(num_nodes, connectivity="distance", threshold=0.1, device=None):
    # 简化版本：创建一个基于距离的完全图
    # 在实际应用中，应该基于实际的地理位置或其他特征来构建图
    if connectivity == "distance":
        # 假设节点是在2D网格中排列的
        grid_size = int(np.sqrt(num_nodes))
        positions = np.array([(i % grid_size, i // grid_size) for i in range(num_nodes)])
        
        # 计算节点间的欧几里得距离
        dist_matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(num_nodes):
                dist_matrix[i, j] = np.sqrt(np.sum((positions[i] - positions[j])**2))
        
        # 将距离转换为相似度（距离越远，相似度越低）
        similarity = np.exp(-dist_matrix / dist_matrix.std())
        
        # 阈值化，去除弱连接
        adj_matrix = np.where(similarity > threshold, similarity, 0)
        
        # 添加自环
        np.fill_diagonal(adj_matrix, 1.0)
        
        # 归一化邻接矩阵
        rowsum = np.array(adj_matrix.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)
        normalized_adj = np.dot(np.dot(d_mat_inv_sqrt, adj_matrix), d_mat_inv_sqrt)
        
    else:  # 默认创建一个完全连接的图
        normalized_adj = np.ones((num_nodes, num_nodes)) / num_nodes
    
    # 转换为张量
    adj_tensor = torch.FloatTensor(normalized_adj)
    if device:
        adj_tensor = adj_tensor.to(device)
    
    return adj_tensor

# STGCN模型
class STGCN(nn.Module):
    def __init__(self, num_grids=2655, hidden_dim=256, seq_length=168, num_nodes=10):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        self.num_nodes = num_nodes
        
        # 网格和POI编码器
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        
        # 时间特征投影
        self.time_projection = nn.Linear(12, hidden_dim)
        
        # 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        
        # 投影层，将hidden_dim投影到可以被num_nodes整除的维度
        self.node_projection = nn.Linear(hidden_dim, num_nodes * (hidden_dim // num_nodes))
        
        # STGCN层
        self.features_per_node = hidden_dim // num_nodes
        self.st_conv1 = STConvBlock(self.features_per_node, 64, kernel_size=3)
        self.st_conv2 = STConvBlock(64, 32, kernel_size=3)
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        
        # 虚拟潜变量参数 (只为了保持与原始TRGVAE模型的输出形式一致)
        self.mu = nn.Parameter(torch.zeros(1, 128))
        self.logvar = nn.Parameter(torch.zeros(1, 128))
    
    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)  # [batch_size, hidden_dim]
        poi_emb = self.poi_encoder(poi_features)  # [batch_size, hidden_dim]
        time_emb = self.time_projection(time_features)  # [batch_size, seq_length, hidden_dim]
        
        # 扩展网格和POI嵌入以匹配时间特征的形状
        grid_emb = grid_emb.unsqueeze(1).expand(-1, self.seq_length, -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, self.seq_length, -1)
        
        # 特征融合
        combined = torch.cat([time_emb, grid_emb, poi_emb], dim=-1)
        fused_features = self.feature_fusion(combined)  # [batch_size, seq_length, hidden_dim]
        
        # 投影到适合网格的形状
        projected_features = self.node_projection(fused_features)  # [batch_size, seq_length, num_nodes*features_per_node]
        
        # 重塑特征以适应图卷积
        node_features = projected_features.view(batch_size, self.seq_length, self.num_nodes, self.features_per_node)
        
        # 构建图结构（可以更改为动态构建或预计算）
        adj = build_graph(self.num_nodes, device=fused_features.device)
        adj = adj.unsqueeze(0).expand(batch_size, -1, -1)  # 扩展到批次维度
        
        # 应用STGCN层
        out = self.st_conv1(node_features, adj)
        out = self.st_conv2(out, adj)
        
        # 输出层
        out = self.output_layer(out)  # [batch_size, seq_length, num_nodes, 1]
        
        # 重塑以获得最终预测，将所有节点的输出整合为一个序列
        predictions = out.squeeze(-1).mean(dim=2)  # [batch_size, seq_length]
        
        # 返回预测和虚拟潜变量 (为保持与原始TRGVAE模型接口一致)
        mu = self.mu.expand(batch_size, -1)
        logvar = self.logvar.expand(batch_size, -1)
        
        return predictions, mu, logvar

# 虚拟KL散度损失 (为了保持与原始模型接口一致)
def kl_divergence_loss(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

# 计算指标 - 更新为PCC优先
def compute_metrics(pred, target):
    # 转换为CPU上的numpy数组用于计算PCC
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    # 计算MSE和MAE
    mse = nn.functional.mse_loss(pred, target).item()
    mae = nn.functional.l1_loss(pred, target).item()
    
    # 对每个样本单独计算PCC并取平均值
    batch_size = pred.size(0)
    pcc_sum = 0.0
    valid_count = 0
    
    for i in range(batch_size):
        # 避免常数序列导致的无效PCC计算
        if np.std(pred_np[i]) > 1e-8 and np.std(target_np[i]) > 1e-8:
            try:
                # 计算每个样本的PCC
                curr_pcc, _ = pearsonr(pred_np[i], target_np[i])
                # 处理可能的NaN值
                if not np.isnan(curr_pcc):
                    pcc_sum += curr_pcc
                    valid_count += 1
            except:
                # 忽略可能的计算错误
                pass
    
    # 计算平均PCC，避免除零错误
    avg_pcc = pcc_sum / max(valid_count, 1)
    
    return mse, mae, avg_pcc

# 组合损失函数
class STGCNLoss(nn.Module):
    def __init__(self, kl_weight=0.1, trend_weight=0.2):
        super().__init__()
        self.kl_weight = kl_weight
        self.trend_weight = trend_weight
    
    def forward(self, pred, target, mu, logvar):
        # 重构损失
        recon_loss = F.mse_loss(pred, target)
        
        # KL散度损失
        kl_loss = kl_divergence_loss(mu, logvar)
        
        # 趋势损失（惩罚趋势不匹配）
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        trend_loss = F.l1_loss(pred_diff, target_diff)
        
        # 总损失
        total_loss = recon_loss + self.kl_weight * kl_loss + self.trend_weight * trend_loss
        
        return total_loss, recon_loss, kl_loss, trend_loss

# 训练函数
def train_model(model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=32):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 创建日志目录和文件
    log_dir = '/home/wenby/experiment/Llama3.2/original/logs/'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'STGCN_log.txt')
    
    # 创建模型保存目录
    model_dir = '/home/wenby/experiment/Llama3.2/baseline/model/STGCN/'
    os.makedirs(model_dir, exist_ok=True)
    
    # 设置模型保存路径
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/STGCN/STGCN_best_model.pth'
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/STGCN/STGCN_final_model.pth'
    
    # 写入日志标题行
    with open(log_file, 'w') as f:
        f.write('epoch,train_loss,train_recon_loss,train_kl_loss,train_trend_loss,val_mse,val_mae,val_pcc,test_mse,test_mae,test_pcc\n')
    
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=4
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=4
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=4
    )
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-5)
    criterion = STGCNLoss(kl_weight=0.05, trend_weight=0.15)
    
    # 使用PCC作为最佳模型选择标准（注意是负值，越高越好）
    best_val_pcc = -float('inf')  # 保留用于保存最佳模型
    
    # KL退火
    kl_weight = 0.0
    kl_annealing_factor = 1.0 / (epochs // 3)  # 在前1/3的epoch中逐渐增加KL权重

    for epoch in range(epochs):
        # 更新KL权重
        if epoch < epochs // 3:
            kl_weight = min(0.05, kl_weight + kl_annealing_factor)
            criterion.kl_weight = kl_weight
        
        model.train()
        total_loss = 0.0
        total_recon_loss = 0.0
        total_kl_loss = 0.0
        total_trend_loss = 0.0
        
        # 训练阶段
        for batch in train_loader:
            optimizer.zero_grad()
            
            batch = {
                k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                else v.to(device) 
                for k, v in batch.items()
            }
            
            pred, mu, logvar = model(
                batch['grid_id'],
                batch['time_features'],
                batch['poi']
            )
            
            target = batch['target_inflow']
            loss, recon_loss, kl_loss, trend_loss = criterion(pred, target, mu, logvar)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item() * target.size(0)
            total_recon_loss += recon_loss.item() * target.size(0)
            total_kl_loss += kl_loss.item() * target.size(0)
            total_trend_loss += trend_loss.item() * target.size(0)
        
        # 验证阶段
        model.eval()
        val_mse, val_mae, val_pcc = 0.0, 0.0, 0.0
        val_valid_pcc_samples = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                pred, _, _ = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                target = batch['target_inflow']
                mse, mae, pcc = compute_metrics(pred, target)
                val_mse += mse * target.size(0)
                val_mae += mae * target.size(0)
                
                # 只有当PCC有效时才累加
                if not np.isnan(pcc):
                    val_pcc += pcc * target.size(0)
                    val_valid_pcc_samples += target.size(0)
        
        # 测试阶段
        test_mse, test_mae, test_pcc = 0.0, 0.0, 0.0
        test_valid_pcc_samples = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                pred, _, _ = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                target = batch['target_inflow']
                mse, mae, pcc = compute_metrics(pred, target)
                test_mse += mse * target.size(0)
                test_mae += mae * target.size(0)
                
                # 只有当PCC有效时才累加
                if not np.isnan(pcc):
                    test_pcc += pcc * target.size(0)
                    test_valid_pcc_samples += target.size(0)
        
        # 计算平均值
        train_loss = total_loss / len(train_loader.dataset)
        train_recon_loss = total_recon_loss / len(train_loader.dataset)
        train_kl_loss = total_kl_loss / len(train_loader.dataset)
        train_trend_loss = total_trend_loss / len(train_loader.dataset)
        
        # 验证阶段
        val_mse /= len(val_loader.dataset)
        val_mae /= len(val_loader.dataset)
        val_pcc = val_pcc / max(val_valid_pcc_samples, 1)  # 避免除零错误
        
        # 测试阶段
        test_mse /= len(test_loader.dataset)
        test_mae /= len(test_loader.dataset)
        test_pcc = test_pcc / max(test_valid_pcc_samples, 1)  # 避免除零错误
        
        # 打印结果
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"训练损失: {train_loss:.4f} (重构: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f}, 趋势: {train_trend_loss:.4f})")
        print(f"验证集指标 - MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
        print(f"测试集指标 - MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")

        # 写入日志
        with open(log_file, 'a') as f:
            log_line = f"{epoch+1},{train_loss:.4f},{train_recon_loss:.4f},{train_kl_loss:.4f},{train_trend_loss:.4f},{val_mse:.4f},{val_mae:.4f},{val_pcc:.4f},{test_mse:.4f},{test_mae:.4f},{test_pcc:.4f}\n"
            f.write(log_line)
        
        # 保存最佳模型 - 使用PCC作为指标
        if val_pcc > best_val_pcc:
            best_val_pcc = val_pcc
            # 保存最佳模型
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_mse': val_mse,
                'val_mae': val_mae,
                'val_pcc': val_pcc,
                'test_mse': test_mse,
                'test_mae': test_mae,
                'test_pcc': test_pcc
            }, best_model_path)
            print(f"最佳模型已保存到 {best_model_path}")
        
        # 更新学习率 - 使用PCC作为指标（取负值，使得越高越好的PCC表现为越低越好，以符合scheduler的mode='min'）
        scheduler.step(-val_pcc)
    
    # 保存最终模型
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_mse': val_mse,
        'val_mae': val_mae,
        'val_pcc': val_pcc,
        'test_mse': test_mse,
        'test_mae': test_mae,
        'test_pcc': test_pcc
    }, final_model_path)
    print(f"最终模型已保存到 {final_model_path}")
    
    return model 

# 主函数
if __name__ == "__main__":
    # 创建模型
    model = STGCN(num_grids=2655, hidden_dim=256, seq_length=168, num_nodes=10)
    
    # 加载数据集
    train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    
    # 开始训练
    trained_model = train_model(
        model=model,
        train_set=train_set, 
        val_set=val_set, 
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,
        batch_size=32
    ) 