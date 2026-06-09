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
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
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

# ARIMA层实现 - 用于处理时间序列数据
class ARIMALayer(nn.Module):
    def __init__(self, hidden_dim, p=3, d=1, q=1):
        """
        p: 自回归项数量 (AR)
        d: 差分阶数 (I)
        q: 移动平均项数量 (MA)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.p = p  # AR阶数
        self.d = d  # 差分阶数
        self.q = q  # MA阶数
        
        # AR参数 - 自回归系数
        self.ar_weights = nn.Parameter(torch.randn(p, hidden_dim) * 0.1)
        
        # MA参数 - 移动平均系数
        self.ma_weights = nn.Parameter(torch.randn(q, hidden_dim) * 0.1)
        
        # 整合层 - 处理差分的恢复
        self.integration_layer = nn.Linear(d+1, 1)
        
        # 偏置项
        self.bias = nn.Parameter(torch.zeros(hidden_dim))
        
        # 最终投影
        self.output_proj = nn.Linear(hidden_dim, 1)
    
    def forward(self, x, prev_errors=None):
        """
        x: 输入序列 [batch_size, seq_len, hidden_dim]
        prev_errors: 先前的预测误差 [batch_size, q, hidden_dim] 或 None
        """
        batch_size, seq_len, _ = x.shape
        
        # 初始化结果
        outputs = []
        errors = []
        
        # 初始化MA部分的误差
        if prev_errors is None:
            prev_errors = torch.zeros(batch_size, self.q, self.hidden_dim, device=x.device)
        
        # 逐步预测
        for t in range(seq_len):
            current_x = x[:, t]  # [batch_size, hidden_dim]
            
            # 计算自回归项 (AR部分)
            ar_term = torch.zeros_like(current_x)
            for i in range(min(t, self.p)):
                ar_term += torch.matmul(x[:, t-i-1], self.ar_weights[i].unsqueeze(1))
            
            # 计算移动平均项 (MA部分)
            ma_term = torch.zeros_like(current_x)
            for i in range(min(len(errors), self.q)):
                ma_term += torch.matmul(errors[-(i+1)], self.ma_weights[i].unsqueeze(1))
            
            # 非线性激活
            combined = ar_term + ma_term + self.bias
            # 输出预测
            pred = self.output_proj(combined)
            outputs.append(pred)
            
            # 如果有真实值，计算误差
            if t < seq_len - 1:
                error = current_x - combined
                errors.append(error)
        
        # 将outputs列表转换为形状为[batch_size, seq_len, 1]的张量
        stacked_outputs = torch.stack(outputs, dim=1)
        return stacked_outputs

# ARIMA模型
class ARIMAModel(nn.Module):
    def __init__(self, num_grids=2655, hidden_dim=256, latent_dim=128, seq_length=168):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        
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
        
        # 季节性提取 - 捕获每日和每周模式
        self.seasonality_detector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        
        # 差分层 - 计算不同阶数的差分
        self.diff_layer = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        
        # ARIMA处理器
        self.arima_layer = ARIMALayer(hidden_dim, p=3, d=1, q=1)
        
        # 趋势调整层
        self.trend_adjuster = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 为了保持与原模型兼容的接口，添加用于生成虚拟mu和logvar的层
        self.dummy_mu_layer = nn.Linear(hidden_dim, latent_dim)
        self.dummy_logvar_layer = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)  # [batch_size, hidden_dim]
        poi_emb = self.poi_encoder(poi_features)  # [batch_size, hidden_dim]
        
        # 为每个时间步复制网格和POI嵌入
        grid_emb_seq = grid_emb.unsqueeze(1).expand(-1, self.seq_length, -1)  # [batch_size, seq_len, hidden_dim]
        poi_emb_seq = poi_emb.unsqueeze(1).expand(-1, self.seq_length, -1)    # [batch_size, seq_len, hidden_dim]
        
        # 时间特征投影
        time_emb = self.time_projection(time_features)  # [batch_size, seq_len, hidden_dim]
        
        # 特征融合
        combined_features = []
        for t in range(self.seq_length):
            # 融合每个时间步的特征
            combined_t = torch.cat([
                time_emb[:, t], 
                grid_emb_seq[:, t], 
                poi_emb_seq[:, t]
            ], dim=-1)
            
            fused_t = self.feature_fusion(combined_t)
            combined_features.append(fused_t)
        
        sequence_features = torch.stack(combined_features, dim=1)  # [batch_size, seq_len, hidden_dim]
        
        # 季节性检测 - 提取周期性模式
        seasonal_component = self.seasonality_detector(sequence_features)
        
        # 差分处理 - 使序列平稳
        diff_output, _ = self.diff_layer(sequence_features)
        
        # ARIMA预测
        arima_predictions = self.arima_layer(diff_output)  # [batch_size, seq_len, 1]
        
        # 趋势调整
        trend_adjustment = self.trend_adjuster(sequence_features)  # [batch_size, seq_len, 1]
        
        # 最终预测 = ARIMA预测 + 趋势调整 (尺度匹配)
        final_predictions = arima_predictions + trend_adjustment
        
        # 生成虚拟mu和logvar以保持与原模型接口一致
        avg_features = torch.mean(sequence_features, dim=1)  # [batch_size, hidden_dim]
        dummy_mu = self.dummy_mu_layer(avg_features)
        dummy_logvar = self.dummy_logvar_layer(avg_features)
        
        return final_predictions.squeeze(-1), dummy_mu, dummy_logvar

# 计算指标 - 更新为PCC优先
def compute_metrics(pred, target):
    # 转换为CPU上的numpy数组用于计算PCC
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    # 计算MSE和MAE
    mse = np.mean((pred_np - target_np) ** 2)
    mae = np.mean(np.abs(pred_np - target_np))
    
    # 计算PCC
    pcc = pearsonr(pred_np.flatten(), target_np.flatten())[0]
    
    return mse, mae, pcc

# 组合损失函数
class ARIMALoss(nn.Module):
    def __init__(self, kl_weight=0.1, trend_weight=0.2):
        super().__init__()
        self.kl_weight = kl_weight
        self.trend_weight = trend_weight
    
    def forward(self, pred, target, mu, logvar):
        # 重构损失
        recon_loss = F.mse_loss(pred, target)
        
        # KL散度损失 (为了保持与原模型一致的接口，但这里是占位符)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)
        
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
    log_file = os.path.join(log_dir, 'ARIMA_log.txt')
    
    # 创建模型保存目录
    model_dir = '/home/wenby/experiment/Llama3.2/baseline/model/ARIMA/'
    os.makedirs(model_dir, exist_ok=True)
    
    # 设置模型保存路径
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ARIMA/ARIMA_best_model.pth'
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ARIMA/ARIMA_final_model.pth'
    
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
    criterion = ARIMALoss(kl_weight=0.05, trend_weight=0.15)
    
    # 使用验证集MSE作为最佳模型选择标准
    best_val_mse = float('inf')  # 保留用于保存最佳模型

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
        
        # 保存最佳模型 - 使用MSE作为指标
        if val_mse < best_val_mse:
            best_val_mse = val_mse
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
        
        # 更新学习率 - 使用MSE作为指标
        scheduler.step(val_mse)
    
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
    model = ARIMAModel(num_grids=2655, hidden_dim=256, latent_dim=128, seq_length=168)
    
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