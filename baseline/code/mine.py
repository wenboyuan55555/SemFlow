import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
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
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
import time
import datetime
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingLR
import torch.nn.functional as F

# 设置只使用CUDA 3设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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

class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # 多尺度卷积模块（保持输出长度一致）
        self.conv1 = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(input_dim, hidden_dim, kernel_size=5, padding=4, dilation=2)
        self.conv3 = nn.Conv1d(input_dim, hidden_dim, kernel_size=7, padding=12, dilation=4)
        
        # 门控机制（简化版）
        self.gate = nn.Sequential(
            nn.Linear(3, 3),  # 输入是3个卷积层的权重选择
            nn.Softmax(dim=-1)
        )
        
        # 注意力机制 - 降低头数以减少复杂度
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=2,  # 减少注意力头数
            batch_first=True,
            dropout=0.1
        )
        
        # 初始化权重
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        nn.init.xavier_uniform_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)
        nn.init.xavier_uniform_(self.gate[0].weight)
        nn.init.zeros_(self.gate[0].bias)

    def forward(self, x):
        # 输入x形状：[batch_size, seq_len, input_dim]
        x = x.permute(0, 2, 1)  # [batch, input_dim, seq_len]
        
        # 多尺度特征提取
        c1 = F.gelu(self.conv1(x))  # [batch, hidden, seq_len]
        c2 = F.gelu(self.conv2(x))
        c3 = F.gelu(self.conv3(x))
        
        # 合并特征并计算权重
        combined = torch.stack([c1, c2, c3], dim=1)  # [batch, 3, hidden, seq_len]
        
        # 计算门控权重
        weights = self.gate(combined.permute(0, 3, 2, 1))  # [batch, seq_len, hidden, 3]
        weights = weights.permute(0, 3, 2, 1)  # [batch, 3, hidden, seq_len]
        
        # 加权融合
        weighted = (combined * weights).sum(dim=1)  # [batch, hidden, seq_len]
        weighted = weighted.permute(0, 2, 1)  # [batch, seq_len, hidden]
        
        # 时序注意力
        attn_out, _ = self.attention(weighted, weighted, weighted)
        
        # 加入残差连接，增加训练稳定性
        return F.gelu(attn_out + weighted)

class SequenceDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.feature_extractor = MultiScaleFeatureExtractor(input_dim, hidden_dim)
        
        # 使用LSTM替代GRU，增加稳定性
        self.lstm = nn.LSTM(
            hidden_dim, 
            hidden_dim, 
            num_layers=1,
            batch_first=True,
            dropout=0.0
        )
        
        # 添加梯度流控制和残差连接
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),  # 归一化增加稳定性
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.GELU(),
            nn.Dropout(0.1),  # 轻微dropout
            nn.Linear(hidden_dim//2, 1)
        )
        
        # 初始化权重
        for m in self.output_proj:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        
    def forward(self, x):
        # 多尺度特征提取
        features = self.feature_extractor(x)  # [batch, seq_len, hidden]
        
        # 使用LSTM处理序列
        lstm_out, _ = self.lstm(features)
        
        # 输出映射
        return self.output_proj(lstm_out).squeeze(-1)

class TimeSeriesGenerationModel(nn.Module):
    def __init__(self, llm_backbone, num_grids=5000, hidden_dim=512, seq_length=168):
        super().__init__()
        self.backbone = llm_backbone
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        
        self.llm_hidden_size = llm_backbone.config.hidden_size
        
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        
        self.time_projection = nn.Linear(12, hidden_dim)
        
        self.fusion = FeatureFusion(hidden_dim)
        
        self.llm_proj_in = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),  # 添加归一化
            nn.Linear(3 * hidden_dim, self.llm_hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),  # 减小dropout
            nn.LayerNorm(self.llm_hidden_size)
        )
        
        self.llm_proj_out = nn.Sequential(
            nn.Linear(self.llm_hidden_size, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),  # 减小dropout
            nn.LayerNorm(hidden_dim)
        )
        
        # 修改解码器
        self.decoder = SequenceDecoder(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            seq_length=seq_length
        )
        
        # 增加残差连接
        self.residual = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim),  # 添加归一化
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),  # 减小dropout
            nn.LayerNorm(hidden_dim)
        )
        
        # 初始化权重
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)
        
        # 初始化线性层
        for module in [self.llm_proj_in, self.llm_proj_out, self.residual]:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, grid_ids, time_features, poi_features):
        assert time_features.dtype == torch.float32
        assert poi_features.dtype == torch.float32
        assert grid_ids.dtype == torch.long
        
        batch_size = grid_ids.size(0)
        
        grid_emb = self.grid_embedding(grid_ids)
        poi_emb = self.poi_encoder(poi_features)
        time_emb = self.time_projection(time_features)
        
        fused_emb = self.fusion(time_emb, poi_emb, grid_emb)
        
        llm_inputs = self.llm_proj_in(fused_emb)
        
        with torch.no_grad():  # 冻结LLM以减少训练不稳定性
            llm_outputs = self.backbone(inputs_embeds=llm_inputs, output_hidden_states=True)
            
        llm_hidden = llm_outputs.hidden_states[-1]
        
        # 增加残差连接 - 使用alpha混合，减小波动
        alpha = 0.7  # 残差权重
        llm_features = alpha * self.llm_proj_out(llm_hidden) + (1-alpha) * self.residual(fused_emb)
        
        sequence = self.decoder(llm_features)
        return sequence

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
    mse = F.mse_loss(pred, target)
    mae = F.l1_loss(pred, target)
    rmse = torch.sqrt(mse)
    return mse.item(), mae.item(), rmse.item()

def train_model(rank, world_size, model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=16):
    try:
        # 添加日志文件路径
        log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/mine.txt'
        # 设定模型保存路径
        best_model_path = '/home/wenby/experiment/Llama3.2/original/Llama3.2/baseline/model/mine/mine_best_model.pth'
        final_model_path = '/home/wenby/experiment/Llama3.2/original/Llama3.2/baseline/model/mine/mine_final_model.pth'
        
        # 确保日志和模型保存目录存在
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
        
        # 不同参数组使用不同学习率
        optimizer_grouped_parameters = [
            {"params": [p for n, p in model.named_parameters() if 'backbone' not in n], "lr": 1e-4},  # 降低主要组件学习率
            {"params": [p for n, p in model.backbone.named_parameters() if p.requires_grad], "lr": 2e-5}  # 大幅降低LLM学习率
        ]
        
        # 使用AdamW, 增加beta2和eps, 减小weight_decay
        optimizer = AdamW(
            optimizer_grouped_parameters, 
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
        patience = 10  # 早停参数
        patience_counter = 0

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
                            pg['lr'] = lr_scale * pg['initial_lr']
                    else:
                        scheduler.step()
                    
                    # 更新EMA模型
                    if ema_params is not None:
                        for name, param in model.named_parameters():
                            if param.requires_grad:
                                ema_params[name] = ema_params[name] * ema_decay + param.data * (1 - ema_decay)
                    
                    step_counter += 1
                
                total_loss += loss.item() * target.size(0) * accumulation_steps
            
            # ================== 修改开始 ================== #
            # 验证阶段
            model.eval()
            val_preds = []
            val_targets = []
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
                    val_preds.append(pred.detach().cpu())
                    val_targets.append(target.detach().cpu())

            val_preds = torch.cat(val_preds)
            val_targets = torch.cat(val_targets)

            # 计算验证指标
            val_mse = F.mse_loss(val_preds, val_targets).item()
            val_mae = F.l1_loss(val_preds, val_targets).item()
            val_rmse = torch.sqrt(torch.tensor(val_mse)).item()

            # 计算PCC（添加边界条件处理）
            pred_flat = val_preds.view(-1)
            target_flat = val_targets.view(-1)
            if len(pred_flat) < 2 or torch.std(pred_flat) == 0 or torch.std(target_flat) == 0:
                val_pcc = 0.0
            else:
                pcc_matrix = torch.corrcoef(torch.stack([pred_flat, target_flat]))
                val_pcc = pcc_matrix[0, 1].item()
                val_pcc = 0.0 if torch.isnan(torch.tensor(val_pcc)) else val_pcc

            # 测试阶段
            test_preds = []
            test_targets = []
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
                    test_preds.append(pred.detach().cpu())
                    test_targets.append(target.detach().cpu())

            test_preds = torch.cat(test_preds)
            test_targets = torch.cat(test_targets)

            # 计算测试指标
            test_mse = F.mse_loss(test_preds, test_targets).item()
            test_mae = F.l1_loss(test_preds, test_targets).item()
            test_rmse = torch.sqrt(torch.tensor(test_mse)).item()

            # 计算PCC（添加边界条件处理）
            pred_flat_test = test_preds.view(-1)
            target_flat_test = test_targets.view(-1)
            if len(pred_flat_test) < 2 or torch.std(pred_flat_test) == 0 or torch.std(target_flat_test) == 0:
                test_pcc = 0.0
            else:
                pcc_matrix_test = torch.corrcoef(torch.stack([pred_flat_test, target_flat_test]))
                test_pcc = pcc_matrix_test[0, 1].item()
                test_pcc = 0.0 if torch.isnan(torch.tensor(test_pcc)) else test_pcc

            # 计算平均值（保持原有逻辑）
            train_loss = total_loss / len(train_loader.dataset)
            val_mse = val_mse  # 注意：这里已经是全局计算，不需要再除以dataset长度
            val_mae = val_mae
            test_mse = test_mse
            test_mae = test_mae

            # 记录日志（更新格式）
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_message = (
                f"[{timestamp}] Epoch {epoch+1}/{epochs}\n"
                f"Train Loss: {train_loss:.4f}\n"
                f"Val Metrics - MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, PCC: {val_pcc:.4f}\n"
                f"Test Metrics - MSE: {test_mse:.4f}, MAE: {test_mae:.4f},  PCC: {test_pcc:.4f}\n"
                f"{'-'*50}\n"
            )

            with open(log_file_path, 'a') as log_file:
                log_file.write(log_message)

            # 打印结果（更新格式）
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
            print(f"Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")
            # ================== 修改结束 ================== #
            
            # 保存当前最佳模型
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                # 保存模型
                torch.save(model.state_dict(), best_model_path)
                dump({'inflow_scaler': inflow_scaler, 'poi_scaler': poi_scaler}, 'scalers.joblib')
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
    
    # 模型配置（关键修改：仅设置torch_dtype）
    config = AutoConfig.from_pretrained('/home/wenby/experiment/Llama3.2/model')
    config.update({
        "torch_dtype": torch.float32  # 明确指定使用float32
    })
    
    # 加载LLM（移除bfloat16设置）
    backbone = AutoModelForCausalLM.from_pretrained(
        '/home/wenby/experiment/Llama3.2/model',
        config=config,
        device_map={'': 0}  # 强制使用第一个可见的GPU
    )
    
    # 冻结参数策略调整（减少微调层数）
    for param in backbone.parameters():
        param.requires_grad = False
    for layer in backbone.model.layers[-6:]:  # 只微调最后6层
        for param in layer.parameters():
            param.requires_grad = True
    
    # 创建模型实例
    base_model = TimeSeriesGenerationModel(
        backbone,
        hidden_dim=512,  # 降低隐藏层维度
        seq_length=168
    )
    
    # 启动单GPU训练
    train_model(
        rank=0, 
        world_size=1, 
        model=base_model,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,  # 增加训练轮次
        batch_size=8  # 减小批次大小
    )

if __name__ == "__main__":
    # 添加显存监控
    torch.cuda.empty_cache()
    
    # 执行前显存状态检查
    if torch.cuda.is_available():
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main()