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
os.environ['CUDA_VISIBLE_DEVICES'] = '2' # 请根据实际情况修改GPU ID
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

# 扩散图卷积层
class DiffusionGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels, k, adj_matrix):
        super(DiffusionGraphConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.k = k
        self.register_buffer('adj_matrix', adj_matrix) # P_forward and P_backward
        self.weights = nn.Parameter(torch.FloatTensor(k * in_channels, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weights)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        # x: [batch_size, num_nodes, in_channels]
        batch_size, num_nodes, _ = x.shape
        
        # Diffusion process
        x_diffusion = [x]
        current_x = x
        for _ in range(self.k - 1):
            current_x = torch.matmul(self.adj_matrix, current_x) # Shape: [batch, num_nodes, in_channels]
            x_diffusion.append(current_x)
        
        x_diffusion = torch.cat(x_diffusion, dim=-1) # Shape: [batch, num_nodes, k*in_channels]
        
        # Apply weights and bias
        output = torch.matmul(x_diffusion, self.weights) + self.bias # Shape: [batch, num_nodes, out_channels]
        return output

# DCRNN Cell
class DCRNNCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, k, adj_matrix):
        super(DCRNNCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.diffusion_conv_gate = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim * 2, k, adj_matrix)
        self.diffusion_conv_candidate = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, k, adj_matrix)

    def forward(self, x, h_prev):
        # x: [batch_size, num_nodes, input_dim]
        # h_prev: [batch_size, num_nodes, hidden_dim]
        combined = torch.cat([x, h_prev], dim=-1) # [batch_size, num_nodes, input_dim + hidden_dim]
        
        # Compute gates
        gates = self.diffusion_conv_gate(combined) # [batch_size, num_nodes, hidden_dim * 2]
        r, u = torch.split(gates, self.hidden_dim, dim=-1)
        r = torch.sigmoid(r)
        u = torch.sigmoid(u)
        
        # Compute candidate hidden state
        combined_candidate = torch.cat([x, r * h_prev], dim=-1)
        c = self.diffusion_conv_candidate(combined_candidate) # [batch_size, num_nodes, hidden_dim]
        c = torch.tanh(c)
        
        # Compute next hidden state
        h_next = u * h_prev + (1 - u) * c
        
        return h_next

# POI编码器 (保持不变)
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

# 网格嵌入 (保持不变)
class GridEmbedding(nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

# 构建图结构 (复用STGCN的)
def build_graph(num_nodes, connectivity="distance", threshold=0.1, device=None):
    if connectivity == "distance":
        grid_size = int(np.sqrt(num_nodes))
        positions = np.array([(i % grid_size, i // grid_size) for i in range(num_nodes)])
        dist_matrix = np.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(num_nodes):
                dist_matrix[i, j] = np.sqrt(np.sum((positions[i] - positions[j])**2))
        similarity = np.exp(-dist_matrix / dist_matrix.std())
        adj_matrix = np.where(similarity > threshold, similarity, 0)
        np.fill_diagonal(adj_matrix, 1.0)
        rowsum = np.array(adj_matrix.sum(1))
        d_inv_sqrt = np.power(rowsum, -0.5).flatten()
        d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
        d_mat_inv_sqrt = np.diag(d_inv_sqrt)
        normalized_adj = np.dot(np.dot(d_mat_inv_sqrt, adj_matrix), d_mat_inv_sqrt)
    else:
        normalized_adj = np.ones((num_nodes, num_nodes)) / num_nodes
    
    adj_tensor = torch.FloatTensor(normalized_adj)
    if device:
        adj_tensor = adj_tensor.to(device)
    return adj_tensor

# DCRNN模型
class DCRNN(nn.Module):
    def __init__(self, num_grids=2655, poi_dim=14, time_dim=12, embed_dim=256, 
                 rnn_hidden_dim=64, num_nodes=10, k=2, seq_length=168):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_length = seq_length
        self.rnn_hidden_dim = rnn_hidden_dim
        self.k = k
        
        # 嵌入层
        self.grid_embedding = GridEmbedding(num_grids, embed_dim)
        self.poi_encoder = POIEncoder(poi_dim, embed_dim)
        self.time_projection = nn.Linear(time_dim, embed_dim)
        
        # 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim * 2, embed_dim)
        )
        
        # 根据num_nodes计算每个节点的特征维度
        self.features_per_node = embed_dim // num_nodes
        
        # 维度调整以匹配节点数 (输入到DCRNN的维度)
        self.input_proj = nn.Linear(embed_dim, num_nodes * self.features_per_node)
        
        # 添加一个节点特征到RNN隐藏维度的映射
        self.node_feature_proj = nn.Linear(self.features_per_node, rnn_hidden_dim)
        
        # 邻接矩阵
        self.adj_matrix = build_graph(num_nodes) # 在初始化时构建一次
        
        # DCRNN Cell
        self.dcrnn_cell = DCRNNCell(rnn_hidden_dim, rnn_hidden_dim, k, self.adj_matrix)
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(rnn_hidden_dim, rnn_hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(rnn_hidden_dim // 2, 1) # 每个节点输出一个值
        )
        
        # 虚拟潜变量参数 (保持与原始TRGVAE模型的输出形式一致)
        self.mu = nn.Parameter(torch.zeros(1, 128))
        self.logvar = nn.Parameter(torch.zeros(1, 128))
    
    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        device = grid_ids.device
        self.adj_matrix = self.adj_matrix.to(device) # 确保邻接矩阵在正确的设备上
        
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)  # [batch_size, embed_dim]
        poi_emb = self.poi_encoder(poi_features)  # [batch_size, embed_dim]
        time_emb = self.time_projection(time_features)  # [batch_size, seq_length, embed_dim]
        
        # 扩展网格和POI嵌入以匹配时间特征的形状
        grid_emb = grid_emb.unsqueeze(1).expand(-1, self.seq_length, -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, self.seq_length, -1)
        
        # 特征融合
        combined = torch.cat([time_emb, grid_emb, poi_emb], dim=-1)
        fused_features = self.feature_fusion(combined)  # [batch_size, seq_length, embed_dim]
        
        # 投影到节点特征维度
        node_input = self.input_proj(fused_features) # [batch_size, seq_length, num_nodes*features_per_node]
        
        # 重塑特征以适应图卷积
        node_features = node_input.view(batch_size, self.seq_length, self.num_nodes, self.features_per_node)
        
        # 初始化隐藏状态
        h = torch.zeros(batch_size, self.num_nodes, self.rnn_hidden_dim, device=device)
        
        # DCRNN 循环
        outputs = []
        for t in range(self.seq_length):
            # 获取当前时间步的特征
            current_features = node_features[:, t, :, :] # [batch_size, num_nodes, features_per_node]
            
            # 将每个节点的特征维度投影到RNN隐藏维度
            current_input = self.node_feature_proj(current_features) # [batch_size, num_nodes, rnn_hidden_dim]
            
            # 应用DCRNN单元
            h = self.dcrnn_cell(current_input, h) # h: [batch_size, num_nodes, rnn_hidden_dim]
            outputs.append(h)
            
        outputs = torch.stack(outputs, dim=1) # [batch_size, seq_length, num_nodes, rnn_hidden_dim]
        
        # 应用输出层
        predictions_nodes = self.output_layer(outputs) # [batch_size, seq_length, num_nodes, 1]
        
        # 重塑以获得最终预测，将所有节点的输出整合为一个序列 (例如取平均)
        predictions = predictions_nodes.squeeze(-1).mean(dim=2) # [batch_size, seq_length]
        
        # 返回预测和虚拟潜变量 (为保持与原始TRGVAE模型接口一致)
        mu = self.mu.expand(batch_size, -1)
        logvar = self.logvar.expand(batch_size, -1)
        
        return predictions, mu, logvar

# 虚拟KL散度损失 (保持与原始模型接口一致)
def kl_divergence_loss(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

# 计算指标 - 更新为PCC优先
def compute_metrics(pred, target):
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    mse = nn.functional.mse_loss(pred, target).item()
    mae = nn.functional.l1_loss(pred, target).item()
    batch_size = pred.size(0)
    pcc_sum = 0.0
    valid_count = 0
    for i in range(batch_size):
        if np.std(pred_np[i]) > 1e-8 and np.std(target_np[i]) > 1e-8:
            try:
                curr_pcc, _ = pearsonr(pred_np[i], target_np[i])
                if not np.isnan(curr_pcc):
                    pcc_sum += curr_pcc
                    valid_count += 1
            except:
                pass
    avg_pcc = pcc_sum / max(valid_count, 1)
    return mse, mae, avg_pcc

# 组合损失函数 (重命名为DCRNNLoss)
class DCRNNLoss(nn.Module):
    def __init__(self, kl_weight=0.1, trend_weight=0.2):
        super().__init__()
        self.kl_weight = kl_weight
        self.trend_weight = trend_weight
    
    def forward(self, pred, target, mu, logvar):
        recon_loss = F.mse_loss(pred, target)
        kl_loss = kl_divergence_loss(mu, logvar)
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        trend_loss = F.l1_loss(pred_diff, target_diff)
        total_loss = recon_loss + self.kl_weight * kl_loss + self.trend_weight * trend_loss
        return total_loss, recon_loss, kl_loss, trend_loss

# 训练函数 (移除早停)
def train_model(model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=32):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    log_dir = '/home/wenby/experiment/Llama3.2/original/logs/'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'DCRNN_log.txt') # 更新日志文件名
    
    model_dir = '/home/wenby/experiment/Llama3.2/baseline/model/DCRNN/' # 更新模型目录
    os.makedirs(model_dir, exist_ok=True)
    
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/DCRNN/DCRNN_best_model.pth' # 更新最佳模型路径
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/DCRNN/DCRNN_final_model.pth' # 更新最终模型路径
    
    with open(log_file, 'w') as f:
        f.write('epoch,train_loss,train_recon_loss,train_kl_loss,train_trend_loss,val_mse,val_mae,val_pcc,test_mse,test_mae,test_pcc\n')
    
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=4)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4)
    
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-5)
    criterion = DCRNNLoss(kl_weight=0.05, trend_weight=0.15) # 使用DCRNNLoss
    
    best_val_pcc = -float('inf')
    
    # KL退火
    kl_weight = 0.0
    kl_annealing_factor = 1.0 / (epochs // 3)

    for epoch in range(epochs):
        if epoch < epochs // 3:
            kl_weight = min(0.05, kl_weight + kl_annealing_factor)
            criterion.kl_weight = kl_weight
        
        model.train()
        total_loss, total_recon_loss, total_kl_loss, total_trend_loss = 0.0, 0.0, 0.0, 0.0
        
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) for k, v in batch.items()}
            pred, mu, logvar = model(batch['grid_id'], batch['time_features'], batch['poi'])
            target = batch['target_inflow']
            loss, recon_loss, kl_loss, trend_loss = criterion(pred, target, mu, logvar)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item() * target.size(0)
            total_recon_loss += recon_loss.item() * target.size(0)
            total_kl_loss += kl_loss.item() * target.size(0)
            total_trend_loss += trend_loss.item() * target.size(0)
        
        model.eval()
        val_mse, val_mae, val_pcc = 0.0, 0.0, 0.0
        val_valid_pcc_samples = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) for k, v in batch.items()}
                pred, _, _ = model(batch['grid_id'], batch['time_features'], batch['poi'])
                target = batch['target_inflow']
                mse, mae, pcc = compute_metrics(pred, target)
                val_mse += mse * target.size(0)
                val_mae += mae * target.size(0)
                if not np.isnan(pcc):
                    val_pcc += pcc * target.size(0)
                    val_valid_pcc_samples += target.size(0)
        
        test_mse, test_mae, test_pcc = 0.0, 0.0, 0.0
        test_valid_pcc_samples = 0
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) for k, v in batch.items()}
                pred, _, _ = model(batch['grid_id'], batch['time_features'], batch['poi'])
                target = batch['target_inflow']
                mse, mae, pcc = compute_metrics(pred, target)
                test_mse += mse * target.size(0)
                test_mae += mae * target.size(0)
                if not np.isnan(pcc):
                    test_pcc += pcc * target.size(0)
                    test_valid_pcc_samples += target.size(0)
        
        train_loss = total_loss / len(train_loader.dataset)
        train_recon_loss = total_recon_loss / len(train_loader.dataset)
        train_kl_loss = total_kl_loss / len(train_loader.dataset)
        train_trend_loss = total_trend_loss / len(train_loader.dataset)
        val_mse /= len(val_loader.dataset)
        val_mae /= len(val_loader.dataset)
        val_pcc = val_pcc / max(val_valid_pcc_samples, 1)
        test_mse /= len(test_loader.dataset)
        test_mae /= len(test_loader.dataset)
        test_pcc = test_pcc / max(test_valid_pcc_samples, 1)
        
        print(f"\nEpoch {epoch+1}/{epochs}")
        print(f"训练损失: {train_loss:.4f} (重构: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f}, 趋势: {train_trend_loss:.4f})")
        print(f"验证集指标 - MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
        print(f"测试集指标 - MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")

        with open(log_file, 'a') as f:
            log_line = f"{epoch+1},{train_loss:.4f},{train_recon_loss:.4f},{train_kl_loss:.4f},{train_trend_loss:.4f},{val_mse:.4f},{val_mae:.4f},{val_pcc:.4f},{test_mse:.4f},{test_mae:.4f},{test_pcc:.4f}\n"
            f.write(log_line)
        
        if val_pcc > best_val_pcc:
            best_val_pcc = val_pcc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_mse': val_mse, 'val_mae': val_mae, 'val_pcc': val_pcc,
                'test_mse': test_mse, 'test_mae': test_mae, 'test_pcc': test_pcc
            }, best_model_path)
            print(f"最佳模型已保存到 {best_model_path}")
        
        scheduler.step(-val_pcc)
    
    # 保存最终模型
    torch.save({
        'epoch': epoch, # 保存最后一个epoch的信息
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_mse': val_mse, 'val_mae': val_mae, 'val_pcc': val_pcc,
        'test_mse': test_mse, 'test_mae': test_mae, 'test_pcc': test_pcc
    }, final_model_path)
    print(f"最终模型已保存到 {final_model_path}")
    
    return model 

# 主函数
if __name__ == "__main__":
    # 创建模型
    model = DCRNN(num_grids=2655, poi_dim=14, time_dim=12, embed_dim=250, 
                  rnn_hidden_dim=64, num_nodes=10, k=2, seq_length=168) 
    # embed_dim=250可以被num_nodes=10整除，features_per_node将是25
    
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