import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.preprocessing import StandardScaler
from torch import nn
import os
from joblib import dump
import random
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import time
import datetime
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
import torch.nn.functional as F
import math
from scipy.stats import pearsonr

# 设置只使用CUDA 3设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
os.environ['NCCL_TIMEOUT'] = '3600'
os.environ['NCCL_DEBUG'] = 'INFO'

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

class GridEmbedding(nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
        # 初始化权重，减少震荡
        nn.init.xavier_uniform_(self.embedding.weight.data)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

class POIEncoder(nn.Module):
    def __init__(self, poi_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(poi_dim, hidden_dim*2)
        self.act1 = nn.GELU()
        self.norm1 = nn.LayerNorm(hidden_dim*2)
        self.drop1 = nn.Dropout(0.1)  # 减小dropout概率
        self.fc2 = nn.Linear(hidden_dim*2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 初始化权重，减少震荡
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        
    def forward(self, poi_feat):
        x = self.fc1(poi_feat)
        x = self.act1(x)
        x = self.norm1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        return self.norm2(x)

class FeatureFusion(nn.Module):
    def __init__(self, hidden_dim, num_heads=8):  # 减少头数，降低复杂度
        super().__init__()
        self.hidden_dim = hidden_dim
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=3 * hidden_dim,
            nhead=num_heads,
            dim_feedforward=3 * hidden_dim * 2,  # 减小前馈层大小
            dropout=0.1,  # 减小dropout
            batch_first=True,
            activation='gelu'  # 更平滑的激活函数
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=1  # 减少层数，降低复杂度
        )
        
        self.feature_importance = nn.Sequential(
            nn.Linear(3 * hidden_dim, (3 * hidden_dim) // 2),
            nn.ReLU(),
            nn.Linear((3 * hidden_dim) // 2, 1),
            nn.Sigmoid()
        )
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
    def forward(self, time_emb, poi_emb, grid_emb):
        batch_size = grid_emb.size(0)
        seq_len = time_emb.size(1)
        
        # Ensure grid_emb and poi_emb are expanded correctly
        grid_emb = grid_emb.unsqueeze(1).expand(-1, seq_len, -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Concatenate features
        combined_features = torch.cat([time_emb, grid_emb, poi_emb], dim=-1)
        
        # Feature importance assessment - 加入梯度缩放以稳定训练
        importance_weights = self.feature_importance(combined_features)
        weighted_features = combined_features * (0.5 + 0.5 * importance_weights)  # 使用残差连接方式
        
        # Transformer encoding
        encoded_features = self.transformer_encoder(weighted_features)
        
        return encoded_features

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        return x + self.pe[:, :x.size(1), :]

class TransformerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        
        # 初始化权重
        for m in self.feed_forward:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x, mask=None):
        # 多头自注意力
        attn_output, _ = self.self_attn(x, x, x, attn_mask=mask)
        x = x + self.dropout(attn_output)
        x = self.norm1(x)
        
        # 前馈神经网络
        ff_output = self.feed_forward(x)
        x = x + self.dropout(ff_output)
        x = self.norm2(x)
        
        return x

class TransformerTimeSeriesModel(nn.Module):
    def __init__(self, num_grids=5000, hidden_dim=512, seq_length=168):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        
        # 网格嵌入
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        
        # POI编码器
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        
        # 时间编码投影
        self.time_projection = nn.Linear(12, hidden_dim)
        
        # 特征融合模块
        self.fusion = FeatureFusion(hidden_dim)
        
        # 特征降维
        self.feature_projector = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.LayerNorm(hidden_dim)
        )
        
        # 位置编码
        self.positional_encoding = PositionalEncoding(hidden_dim)
        
        # Transformer层
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1
            ) for _ in range(4)  # 使用4层Transformer
        ])
        
        # 输出层
        self.output_layers = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        # 初始化时间投影层
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)
        
        # 初始化特征投影层
        for m in self.feature_projector:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        
        # 初始化输出层
        for m in self.output_layers:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, grid_ids, time_features, poi_features):
        # 类型检查
        assert time_features.dtype == torch.float32
        assert poi_features.dtype == torch.float32
        assert grid_ids.dtype == torch.long
        
        batch_size = grid_ids.size(0)
        
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)  # [batch, hidden_dim]
        poi_emb = self.poi_encoder(poi_features)  # [batch, hidden_dim]
        time_emb = self.time_projection(time_features)  # [batch, seq_len, hidden_dim]
        
        # 特征融合
        fused_features = self.fusion(time_emb, poi_emb, grid_emb)  # [batch, seq_len, 3*hidden_dim]
        
        # 特征降维
        projected_features = self.feature_projector(fused_features)  # [batch, seq_len, hidden_dim]
        
        # 添加位置编码
        encoded_features = self.positional_encoding(projected_features)
        
        # Transformer序列建模
        transformer_out = encoded_features
        for layer in self.transformer_layers:
            transformer_out = layer(transformer_out)
        
        # 输出预测
        outputs = self.output_layers(transformer_out).squeeze(-1)  # [batch, seq_len]
        
        return outputs

class StableLoss(nn.Module):
    """更稳定的损失函数，使用梯度裁剪和平滑化"""
    def __init__(self, alpha=0.5, beta=0.3, gamma=1.0):
        super().__init__()
        self.alpha = alpha  # MSE权重
        self.beta = beta   # MAE权重
        self.gamma = gamma  # 平滑L1损失权重
        
    def forward(self, pred, target):
        # 基础损失计算 - 使用多种损失组合提高稳定性
        mse_loss = F.mse_loss(pred, target, reduction='mean')
        mae_loss = F.l1_loss(pred, target, reduction='mean')
        smooth_l1 = F.smooth_l1_loss(pred, target, reduction='mean', beta=0.1)
        
        # 使用更平缓的波动趋势损失
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        
        # 趋势方向一致性，使用余弦相似度而非直接差异
        trend_cosine = F.cosine_embedding_loss(
            pred_diff, 
            target_diff,
            torch.ones(pred_diff.size(0), device=pred.device),
            reduction='mean'
        )
        
        # 组合损失，平衡各项权重
        combined_loss = (
            self.alpha * mse_loss + 
            self.beta * mae_loss + 
            self.gamma * smooth_l1 + 
            0.2 * trend_cosine  # 降低趋势损失权重
        )
        
        return combined_loss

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

def train_model(rank, world_size, model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=16):
    try:
        # 添加日志文件路径
        log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/Transformer_log.txt'
        # 设定模型保存路径
        best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Transformer/Transformer_best_model.pth'
        final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Transformer/Transformer_final_model.pth'
        
        # 确保目录存在
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
        
        open(log_file_path, 'w').close()  # 清空已有日志
        device = torch.device(f'cuda:0')
        model = model.to(device)
        
        # 增加数据加载器的worker数和引入pin_memory
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=2,  # 减少workers数量，降低内存压力
            drop_last=True  # 丢弃不满足batch_size的批次
        )
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size*2,  # 验证时可以用更大的batch
            shuffle=False,
            pin_memory=True,
            num_workers=2
        )
        test_loader = DataLoader(
            test_set,
            batch_size=batch_size*2,
            shuffle=False,
            pin_memory=True,
            num_workers=2
        )
        
        # 优化器设置
        optimizer = AdamW(
            model.parameters(), 
            lr=1e-4,
            weight_decay=0.01,
            betas=(0.9, 0.999),  # 增加动量和累积项
            eps=1e-8  # 增加数值稳定性
        )
        
        # 使用更稳定的损失函数
        criterion = StableLoss(alpha=0.6, beta=0.3, gamma=0.1)
        
        # 使用余弦退火调度器代替OneCycleLR，避免学习率波动
        total_steps = len(train_loader) * epochs
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=1e-6
        )
        
        # 添加EMA优化
        ema_model = None
        if epochs > 10:  # 只在较长训练过程中使用EMA
            # 创建EMA模型更新器
            ema_decay = 0.999
            ema_params = {}
            for name, param in model.named_parameters():
                if param.requires_grad:
                    ema_params[name] = param.data.clone()
        
        best_val_mse = float('inf')

        # 添加学习率预热
        warmup_steps = int(0.05 * total_steps)  # 5%预热
        
        # 梯度累积步数
        accumulation_steps = 4  # 等效增大batch_size
        
        step_counter = 0
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            
            # 训练阶段
            for batch_idx, batch in enumerate(train_loader):
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                
                # 前向传播
                pred = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                
                target = batch['target_inflow']
                loss = criterion(pred, target) / accumulation_steps  # 梯度累积
                
                # 反向传播
                loss.backward()
                
                # 梯度累积
                if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                    # 梯度裁剪，降低大幅度更新
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                    optimizer.step()
                    optimizer.zero_grad()
                    
                    # 预热阶段手动调整学习率
                    if step_counter < warmup_steps:
                        lr_scale = min(1., float(step_counter + 1) / warmup_steps)
                        for pg in optimizer.param_groups:
                            pg['lr'] = lr_scale * (1e-4)  # 初始学习率
                    else:
                        scheduler.step()
                    
                    # 更新EMA模型
                    if ema_params is not None:
                        for name, param in model.named_parameters():
                            if param.requires_grad:
                                ema_params[name] = ema_params[name] * ema_decay + param.data * (1 - ema_decay)
                    
                    step_counter += 1
                
                total_loss += loss.item() * target.size(0) * accumulation_steps
            
            # 验证阶段
            model.eval()
            val_mse, val_mae, val_pcc = 0.0, 0.0, 0.0
            val_samples = 0
            val_valid_pcc_samples = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                        else v.to(device) 
                        for k, v in batch.items()
                    }
                    pred = model(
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
                    
                    val_samples += target.size(0)
            
            # 测试阶段
            test_mse, test_mae, test_pcc = 0.0, 0.0, 0.0
            test_samples = 0
            test_valid_pcc_samples = 0
            with torch.no_grad():
                for batch in test_loader:
                    batch = {
                        k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                        else v.to(device) 
                        for k, v in batch.items()
                    }
                    pred = model(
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
                    
                    test_samples += target.size(0)
                
            # 计算平均值
            train_loss = total_loss / len(train_loader.dataset)
            val_mse /= val_samples
            val_mae /= val_samples
            val_pcc = val_pcc / max(val_valid_pcc_samples, 1)  # 避免除零错误
            test_mse /= test_samples
            test_mae /= test_samples
            test_pcc = test_pcc / max(test_valid_pcc_samples, 1)  # 避免除零错误
            
            # 记录日志
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_message = (
                f"[{timestamp}] Epoch {epoch+1}/{epochs}\n"
                f"Train Loss: {train_loss:.4f}\n"
                f"Val Metrics - MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, PCC: {val_pcc:.4f}\n"
                f"Test Metrics - MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, PCC: {test_pcc:.4f}\n"
                f"{'-'*50}\n"
            )

            with open(log_file_path, 'a') as log_file:
                log_file.write(log_message)

            # 打印结果
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
            print(f"Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")
            
            # 保存当前最佳模型
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                # 保存模型
                torch.save(model.state_dict(), best_model_path)
                dump({'inflow_scaler': inflow_scaler, 'poi_scaler': poi_scaler}, 
                     os.path.join(os.path.dirname(best_model_path), 'scalers.joblib'))
                print("保存最佳模型")

        # 保存最后一轮训练的模型
        torch.save(model.state_dict(), final_model_path)
        print("保存最终模型")

    except Exception as e:
        error_msg = f"[{datetime.datetime.now()}] 训练出错: {str(e)}\n"
        with open(log_file_path, 'a') as log_file:
            log_file.write(error_msg)
        print(f"训练出错: {str(e)}")
    finally:
        completion_msg = f"[{datetime.datetime.now()}] 训练完成\n"
        with open(log_file_path, 'a') as log_file:
            log_file.write(completion_msg)
        print("训练完成")

def main():
    
    # 加载数据集
    train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    
    # 创建Transformer模型实例
    model = TransformerTimeSeriesModel(
        num_grids=5000,  # 最大网格数量
        hidden_dim=512,  # 隐藏层维度
        seq_length=168   # 序列长度
    )
    
    # 启动训练
    train_model(
        rank=0, 
        world_size=1, 
        model=model,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,  # 训练轮次
        batch_size=8   # 批次大小
    )

if __name__ == "__main__":
    # 添加显存监控
    torch.cuda.empty_cache()
    
    # 执行前显存状态检查
    if torch.cuda.is_available():
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 