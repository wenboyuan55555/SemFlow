import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.preprocessing import StandardScaler
from torch import nn
import os
from joblib import dump
import random
import time
import torch.nn.functional as F
import datetime 
from scipy.stats import pearsonr

# 设置只使用CUDA 3设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'

# 设置随机种子以确保可复现性
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 数据加载函数 - 与原始代码相同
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

    train_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[train_ids], norm_poi[train_ids], train_ids, sequence_length
    )
    val_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[val_ids], norm_poi[val_ids], val_ids, sequence_length
    )
    test_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[test_ids], norm_poi[test_ids], test_ids, sequence_length
    )
    
    return train_dataset, val_dataset, test_dataset, inflow_scaler, poi_scaler

# 时间特征编码函数 - 与原始代码相同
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
        diff2 = 0.0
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

# 数据集类 - 与原始代码相同
class CompleteTimeSeriesDataset(Dataset):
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

# 网格嵌入层 - 与原始代码相同
class GridEmbedding(nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

# POI编码器 - 与原始代码相同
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

# 特征融合模块 - 与原始代码相同但稍作修改以适应VAE
class FeatureFusion(nn.Module):
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=3 * hidden_dim,
            nhead=num_heads,
            dim_feedforward=3 * hidden_dim * 4,
            dropout=0.2,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=1
        )
        
    def forward(self, time_emb, poi_emb, grid_emb):
        batch_size = grid_emb.size(0)
        seq_len = time_emb.size(1)
        
        # 确保网格嵌入和POI嵌入正确扩展
        grid_emb = grid_emb.unsqueeze(1).expand(-1, seq_len, -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        # 特征拼接
        combined_features = torch.cat([time_emb, grid_emb, poi_emb], dim=-1)
        
        # Transformer编码
        encoded_features = self.transformer_encoder(combined_features)
        
        return encoded_features

# TimeVAE编码器
class TimeVAEEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, seq_length):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        
        # 减少卷积层数量和复杂度
        self.conv_layers = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(hidden_dim),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, stride=2),
            nn.LeakyReLU(0.1),
            nn.BatchNorm1d(hidden_dim)
        )
        
        # 计算卷积后的序列长度
        self.conv_seq_len = seq_length // 2
        
        # 全连接层
        self.flatten = nn.Flatten()
        fc_input_dim = self.conv_seq_len * hidden_dim
        
        # 均值和方差预测层
        self.fc_mu = nn.Linear(fc_input_dim, latent_dim)
        self.fc_logvar = nn.Linear(fc_input_dim, latent_dim)
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        # 使用更保守的初始化
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                    
    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_dim]
        # 转换为卷积输入形状: [batch_size, input_dim, seq_len]
        x = x.permute(0, 2, 1)
        
        # 通过卷积层
        x = self.conv_layers(x)
        
        # 展平
        x = self.flatten(x)
        
        # 计算均值和对数方差
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        return mu, logvar

# 水平组件（level component）
class LevelComponent(nn.Module):
    def __init__(self, latent_dim, hidden_dim, seq_length, output_dim=1):
        super().__init__()
        self.fc = nn.Linear(latent_dim, hidden_dim)
        self.level = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, z):
        h = F.relu(self.fc(z))
        # 输出一个常数水平值(扩展到整个序列)
        level = self.level(h).unsqueeze(1)
        return level

# 趋势组件（trend component）
class TrendComponent(nn.Module):
    def __init__(self, latent_dim, hidden_dim, seq_length, trend_poly=1, output_dim=1):
        super().__init__()
        self.seq_length = seq_length
        self.trend_poly = trend_poly
        self.output_dim = output_dim
        
        if trend_poly > 0:
            self.fc = nn.Linear(latent_dim, hidden_dim)
            # 为每个多项式系数创建一个线性层
            self.trend_coeffs = nn.ModuleList([
                nn.Linear(hidden_dim, output_dim) for _ in range(trend_poly + 1)
            ])
        
    def forward(self, z):
        if self.trend_poly == 0:
            # 无趋势情况
            return torch.zeros(z.size(0), self.seq_length, self.output_dim, device=z.device)
        
        h = F.relu(self.fc(z))
        
        # 生成时间步
        t = torch.linspace(0, 1, self.seq_length, device=z.device)
        
        # 初始化趋势结果
        trend = torch.zeros(z.size(0), self.seq_length, self.output_dim, device=z.device)
        
        # 计算多项式趋势
        for i, coeff_layer in enumerate(self.trend_coeffs):
            coeff = coeff_layer(h).unsqueeze(1)  # [batch, 1, output_dim]
            trend = trend + coeff * (t.view(1, -1, 1) ** i)
            
        return trend

# 季节性组件（seasonality component）
class SeasonalityComponent(nn.Module):
    def __init__(self, latent_dim, hidden_dim, seq_length, seasonal_periods=None, output_dim=1):
        super().__init__()
        self.seq_length = seq_length
        self.output_dim = output_dim
        
        if seasonal_periods is None:
            # 默认季节性周期：日(24小时)和周(7天)
            self.seasonal_periods = [(24, 24), (7, 24*7)]
        else:
            self.seasonal_periods = seasonal_periods
            
        if len(self.seasonal_periods) > 0:
            self.fc = nn.Linear(latent_dim, hidden_dim)
            
            # 为每个季节性周期创建正弦和余弦权重
            self.seasonal_weights = nn.ModuleList()
            for period, _ in self.seasonal_periods:
                # 每个周期的振幅和相位
                self.seasonal_weights.append(nn.Linear(hidden_dim, 2 * output_dim))
                
    def forward(self, z):
        if len(self.seasonal_periods) == 0:
            # 无季节性情况
            return torch.zeros(z.size(0), self.seq_length, self.output_dim, device=z.device)
        
        h = F.relu(self.fc(z))
        
        # 生成时间步
        t = torch.arange(self.seq_length, device=z.device).float().unsqueeze(0).unsqueeze(-1)  # [1, seq_len, 1]
        
        # 初始化季节性结果
        seasonality = torch.zeros(z.size(0), self.seq_length, self.output_dim, device=z.device)
        
        # 计算各个季节性周期的贡献
        for idx, (period, n_steps) in enumerate(self.seasonal_periods):
            # 计算振幅和相位
            weights = self.seasonal_weights[idx](h)  # [batch, 2*output_dim]
            amp = weights[:, :self.output_dim].unsqueeze(1)  # [batch, 1, output_dim]
            phase = weights[:, self.output_dim:].unsqueeze(1)  # [batch, 1, output_dim]
            
            # 计算季节性因子
            freq = 2 * np.pi / period
            seasonality += amp * torch.sin(freq * t + phase)
            
        return seasonality

# 残差组件（residual component）
class ResidualComponent(nn.Module):
    def __init__(self, latent_dim, hidden_dim, seq_length, output_dim=1):
        super().__init__()
        self.fc = nn.Linear(latent_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, output_dim)
        self.seq_length = seq_length
        
    def forward(self, z):
        batch_size = z.size(0)
        
        # 生成GRU初始隐藏状态
        h = F.relu(self.fc(z))
        h0 = h.unsqueeze(0)  # [1, batch, hidden_dim]
        
        # 创建输入序列(重复隐藏状态)
        x = h.unsqueeze(1).expand(-1, self.seq_length, -1)  # [batch, seq_len, hidden_dim]
        
        # 通过GRU
        outputs, _ = self.gru(x, h0)
        
        # 生成残差
        residual = self.output(outputs)
        
        return residual

# TimeVAE解码器
class TimeVAEDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, seq_length, output_dim=1, trend_poly=1, seasonal_periods=None):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        self.output_dim = output_dim
        
        # 创建各个组件
        self.level_component = LevelComponent(latent_dim, hidden_dim, seq_length, output_dim)
        self.trend_component = TrendComponent(latent_dim, hidden_dim, seq_length, trend_poly, output_dim)
        self.seasonality_component = SeasonalityComponent(latent_dim, hidden_dim, seq_length, seasonal_periods, output_dim)
        self.residual_component = ResidualComponent(latent_dim, hidden_dim, seq_length, output_dim)
        
    def forward(self, z):
        # 计算各个组件
        level = self.level_component(z)
        trend = self.trend_component(z)
        seasonality = self.seasonality_component(z)
        residual = self.residual_component(z)
        
        # 将水平扩展到整个序列
        level = level.expand(-1, self.seq_length, -1)
        
        # 组合各个组件
        output = level + trend + seasonality + residual
        
        return output.squeeze(-1)  # 输出形状: [batch_size, seq_length]

# TimeVAE完整模型
class TimeVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, seq_length, num_grids=2655, 
                 poi_dim=14, trend_poly=1, seasonal_periods=None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.seq_length = seq_length
        
        # 静态特征编码器
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim, hidden_dim)
        self.time_projection = nn.Linear(12, hidden_dim)
        
        # 特征融合
        self.fusion = FeatureFusion(hidden_dim)
        
        # VAE编码器和解码器
        combined_dim = 3 * hidden_dim  # 融合后的特征维度(时间+POI+网格)
        self.encoder = TimeVAEEncoder(combined_dim, hidden_dim, latent_dim, seq_length)
        self.decoder = TimeVAEDecoder(latent_dim, hidden_dim, seq_length, 
                                      output_dim=1, trend_poly=trend_poly, 
                                      seasonal_periods=seasonal_periods)
        
    def encode(self, grid_ids, time_features, poi_features):
        # 特征提取和融合
        grid_emb = self.grid_embedding(grid_ids)
        poi_emb = self.poi_encoder(poi_features)
        time_emb = self.time_projection(time_features)
        
        fused_emb = self.fusion(time_emb, poi_emb, grid_emb)
        
        # 提取最后一个维度作为编码器输入
        encoder_input = fused_emb
        
        # 编码
        mu, logvar = self.encoder(encoder_input)
        
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def decode(self, z):
        # 解码
        return self.decoder(z)
    
    def forward(self, grid_ids, time_features, poi_features):
        # 编码
        mu, logvar = self.encode(grid_ids, time_features, poi_features)
        
        # 重参数化
        z = self.reparameterize(mu, logvar)
        
        # 解码
        reconstructed = self.decode(z)
        
        return reconstructed, mu, logvar

# 损失函数
class VAELoss(nn.Module):
    def __init__(self, beta=1.0, reconstructions_per_sample=1):
        super().__init__()
        self.beta = beta  # KL损失权重系数
        self.reconstructions_per_sample = reconstructions_per_sample
        
    def forward(self, x, recon_x, mu, logvar):
        # 重建损失(MSE)
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        
        # KL散度 - 增加数值稳定性处理
        # 限制logvar范围，防止exp(logvar)爆炸
        logvar = torch.clamp(logvar, min=-20, max=20)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        # 检查并处理无效值
        if torch.isnan(kl_loss) or torch.isinf(kl_loss):
            kl_loss = torch.tensor(0.0, device=x.device)
        
        # 总损失
        total_loss = recon_loss + self.beta * kl_loss
        
        # 平均到批次大小
        batch_size = x.size(0)
        total_loss = total_loss / batch_size
        
        return total_loss, recon_loss / batch_size, kl_loss / batch_size

# 计算评估指标
def compute_metrics(pred, target):
    # 转换为CPU上的numpy数组用于计算PCC
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    
    # 计算MSE和MAE
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()
    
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

# 训练模型函数
def train_model(model, train_set, val_set, test_set, inflow_scaler, poi_scaler, 
                epochs=200, batch_size=32, lr=1e-3, beta=1.0, device='cuda'):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # 设置日志路径
    log_path = '/home/wenby/experiment/Llama3.2/original/logs/TimeVAE_log.txt'
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    # 设定模型保存路径
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TimeVAE/TimeVAE_best_model.pth'
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TimeVAE/TimeVAE_final_model.pth'
    
    # 确保目录存在
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    # 创建或清空日志文件
    open(log_path, 'w').close()
    
    # 数据加载器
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
    
    # 使用更保守的初始化和优化器设置
    # 使用权重衰减来增加正则化
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    # 使用更保守的学习率调度
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=0.2, patience=3, verbose=True, min_lr=1e-6
    )
    
    # 损失函数
    criterion = VAELoss(beta=beta)
    
    # 记录最佳验证损失
    best_val_loss = float('inf')
    patience = 10
    no_improve_epochs = 0
    
    # 初始保存模型
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # 训练
        model.train()
        train_loss = 0.0
        train_recon_loss = 0.0
        train_kl_loss = 0.0
        
        for batch in train_loader:
            # 移动数据到设备
            batch = {
                k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                else v.to(device) 
                for k, v in batch.items()
            }
            
            # 前向传播
            recon_batch, mu, logvar = model(
                batch['grid_id'],
                batch['time_features'],
                batch['poi']
            )
            
            # 计算损失
            loss, recon_loss, kl_loss = criterion(
                batch['target_inflow'],
                recon_batch,
                mu,
                logvar
            )
            
            # 检查损失是否为NaN
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"警告: 在批次处理中检测到NaN/Inf损失值，跳过此批次")
                continue
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            # 更严格的梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            
            # 累计损失
            train_loss += loss.item()
            train_recon_loss += recon_loss.item()
            train_kl_loss += kl_loss.item()
        
        # 计算平均训练损失
        train_loss /= len(train_loader)
        train_recon_loss /= len(train_loader)
        train_kl_loss /= len(train_loader)
        
        # 验证
        model.eval()
        val_loss = 0.0
        val_recon_loss = 0.0
        val_kl_loss = 0.0
        val_mse, val_mae, val_pcc = 0.0, 0.0, 0.0
        val_valid_pcc_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                
                # 前向传播
                recon_batch, mu, logvar = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                
                # 计算损失
                loss, recon_loss, kl_loss = criterion(
                    batch['target_inflow'],
                    recon_batch,
                    mu,
                    logvar
                )
                
                # 累计损失
                val_loss += loss.item()
                val_recon_loss += recon_loss.item()
                val_kl_loss += kl_loss.item()
                
                # 计算评估指标
                mse, mae, pcc = compute_metrics(recon_batch, batch['target_inflow'])
                val_mse += mse * batch['target_inflow'].size(0)
                val_mae += mae * batch['target_inflow'].size(0)
                
                # 只有当PCC有效时才累加
                if not np.isnan(pcc):
                    val_pcc += pcc * batch['target_inflow'].size(0)
                    val_valid_pcc_samples += batch['target_inflow'].size(0)
        
        # 计算平均验证损失和指标
        val_loss /= len(val_loader)
        val_recon_loss /= len(val_loader)
        val_kl_loss /= len(val_loader)
        val_mse /= len(val_loader.dataset)
        val_mae /= len(val_loader.dataset)
        val_pcc = val_pcc / max(val_valid_pcc_samples, 1)  # 避免除零错误
        
        # 学习率调度器步进
        scheduler.step(val_loss)
        
        # 测试
        model.eval()
        test_mse, test_mae, test_pcc = 0.0, 0.0, 0.0
        test_valid_pcc_samples = 0
        
        with torch.no_grad():
            for batch in test_loader:
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                
                # 前向传播
                recon_batch, _, _ = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                
                # 计算评估指标
                mse, mae, pcc = compute_metrics(recon_batch, batch['target_inflow'])
                test_mse += mse * batch['target_inflow'].size(0)
                test_mae += mae * batch['target_inflow'].size(0)
                
                # 只有当PCC有效时才累加
                if not np.isnan(pcc):
                    test_pcc += pcc * batch['target_inflow'].size(0)
                    test_valid_pcc_samples += batch['target_inflow'].size(0)
        
        # 计算平均测试指标
        test_mse /= len(test_loader.dataset)
        test_mae /= len(test_loader.dataset)
        test_pcc = test_pcc / max(test_valid_pcc_samples, 1)  # 避免除零错误
        
        # 计算epoch耗时
        end_time = time.time()
        epoch_time = end_time - start_time

        # 记录日志
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_content = f"""
[{timestamp}] Epoch {epoch+1}/{epochs} ({epoch_time:.2f}s)
[{timestamp}] Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f})
[{timestamp}] Val Loss: {val_loss:.4f} (Recon: {val_recon_loss:.4f}, KL: {val_kl_loss:.4f})
[{timestamp}] Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}
[{timestamp}] Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}
        """

        # 写入日志文件
        with open(log_path, 'a') as f:
            f.write(log_content.strip() + '\n\n')

        # 控制台打印保持不变
        print(f"\nEpoch {epoch+1}/{epochs} [{epoch_time:.2f}s]")
        print(f"Train Loss: {train_loss:.4f} (Recon: {train_recon_loss:.4f}, KL: {train_kl_loss:.4f})")
        print(f"Val Loss: {val_loss:.4f} (Recon: {val_recon_loss:.4f}, KL: {val_kl_loss:.4f})")
        print(f"Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
        print(f"Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            dump({'inflow_scaler': inflow_scaler, 'poi_scaler': poi_scaler}, 
                 os.path.join(os.path.dirname(best_model_path), 'scalers.joblib'))
            print("保存最佳模型")
    
    # 保存最后一轮训练的模型
    torch.save(model.state_dict(), final_model_path)
    print("保存最终模型")
    
    # 最终加载最佳模型
    model.load_state_dict(torch.load(best_model_path))
    
    return model

# 生成时间序列数据
def generate_samples(model, n_samples, time_features, poi_data, grid_ids, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    generated_samples = []
    
    with torch.no_grad():
        for i in range(n_samples):
            # 选择一个随机索引
            idx = random.randint(0, len(grid_ids) - 1)
            
            # 准备输入数据
            grid_id = torch.tensor([grid_ids[idx]], dtype=torch.long).to(device)
            time_feat = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
            poi = torch.tensor(poi_data[idx], dtype=torch.float32).unsqueeze(0).to(device)
            
            # 编码
            mu, logvar = model.encode(grid_id, time_feat, poi)
            
            # 从先验分布采样
            z = torch.randn_like(mu)
            
            # 解码
            sample = model.decode(z)
            
            # 添加到结果
            generated_samples.append(sample.cpu().numpy()[0])
    
    return np.array(generated_samples)

def main():
    # 加载数据
    train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    
    # 定义季节性周期（小时和天）但简化周期
    seasonal_periods = [(24, 24)]  # 只保留一个日周期，简化模型
    
    # 创建模型 - 进一步简化模型防止过拟合
    model = TimeVAE(
        input_dim=64,             # 大幅降低维度
        hidden_dim=32,            # 大幅降低隐藏层维度  
        latent_dim=16,            # 降低潜在空间维度
        seq_length=168,           # 序列长度
        num_grids=2655,           # 网格数量
        poi_dim=14,               # POI特征维度
        trend_poly=0,             # 临时禁用多项式趋势
        seasonal_periods=seasonal_periods  # 简化的季节性周期
    )
    
    # 训练模型
    train_model(
        model=model,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,
        batch_size=8,             # 进一步减小批次大小
        lr=1e-4,                  # 大幅降低学习率
        beta=0.01,                # 显著减小KL散度权重
        device='cuda'
    )
    
    print("模型训练完成！")
    
    # 生成样本
    print("生成样本...")
    samples = generate_samples(
        model=model,
        n_samples=10,
        time_features=train_set.time_features,
        poi_data=train_set.poi_data,
        grid_ids=train_set.grid_ids,
        device='cuda'
    )
    
    print(f"生成了 {len(samples)} 个样本，形状: {samples.shape}")
    
    # 保存生成的样本
    np.save('timevae_generated_samples.npy', samples)
    print("样本已保存至 timevae_generated_samples.npy")

if __name__ == "__main__":
    # 清空CUDA缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 