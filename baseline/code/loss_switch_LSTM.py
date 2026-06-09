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
import math

# 设置只使用CUDA 0设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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

    # 创建好的数据集（用于预训练）
    # 这里可以添加小波变换和填充方法来处理缺失值和噪声
    good_inflow = norm_inflow.copy()
    
    train_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[train_ids], norm_poi[train_ids], train_ids, sequence_length
    )
    val_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[val_ids], norm_poi[val_ids], val_ids, sequence_length
    )
    test_dataset = CompleteTimeSeriesDataset(
        time_steps, norm_inflow[test_ids], norm_poi[test_ids], test_ids, sequence_length
    )
    
    # 创建预训练数据集（同样的大小但使用处理过的数据）
    good_train_dataset = CompleteTimeSeriesDataset(
        time_steps, good_inflow[train_ids], norm_poi[train_ids], train_ids, sequence_length
    )
    
    return train_dataset, good_train_dataset, val_dataset, test_dataset, inflow_scaler, poi_scaler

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
        
        feature = [
            month_sin, month_cos, 
            day_sin, day_cos, 
            hour_sin, hour_cos, 
            weekday_sin, weekday_cos,
            is_weekend, is_peak_hour
        ]
        
        # 初始化差分变量
        diff1 = 0.0
        trend_change = 0.0

        # 计算波动特征
        if i >= 1:  # 当有至少一个前值时计算一阶差分
            diff1 = ts - prev_values[-1]
            
            if i >= 2:  # 当有至少两个前值时计算二阶差分
                diff2 = prev_values[-1] - prev_values[-2]
                trend_change = float(np.sign(diff1) != np.sign(diff2))

        # 添加特征
        feature.extend([diff1, trend_change])
        features.append(feature)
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
        
        # 确保数据维度一致
        if len(grid_inflow) != self.sequence_length:
            # 如果长度不同，则使用截断或填充确保长度一致
            if len(grid_inflow) > self.sequence_length:
                grid_inflow = grid_inflow[:self.sequence_length]
            else:
                # 填充到目标长度
                pad_length = self.sequence_length - len(grid_inflow)
                grid_inflow = np.pad(grid_inflow, (0, pad_length), 'constant', constant_values=0)
        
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
        self.drop1 = nn.Dropout(0.1)
        self.fc2 = nn.Linear(hidden_dim*2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 初始化权重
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

# 时间感知卷积上下文(TCC)块 - 实现论文中的TCC Block
class TCCBlock(nn.Module):
    def __init__(self, input_dim, hidden_dim, dilation=1, kernel_size=2):
        super().__init__()
        # 修正padding计算，确保输出长度与输入长度相同
        # 公式: padding = ((kernel_size-1) * dilation) // 2
        self.dilated_conv = nn.Conv1d(
            input_dim, 
            hidden_dim, 
            kernel_size=kernel_size, 
            padding='same',  # 使用'same'自动计算保持输入输出维度相同的padding
            dilation=dilation
        )
        self.relu = nn.ReLU()
        self.lambda_layer = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.conv1x1 = nn.Conv1d(hidden_dim, input_dim, kernel_size=1)
        
        # 初始化权重
        nn.init.xavier_uniform_(self.dilated_conv.weight)
        nn.init.zeros_(self.dilated_conv.bias)
        nn.init.xavier_uniform_(self.lambda_layer.weight)
        nn.init.zeros_(self.lambda_layer.bias)
        nn.init.xavier_uniform_(self.conv1x1.weight)
        nn.init.zeros_(self.conv1x1.bias)
        
    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_dim]
        # 转换为卷积格式
        x_conv = x.permute(0, 2, 1)  # [batch_size, input_dim, seq_len]
        
        # 膨胀卷积
        dilated_out = self.dilated_conv(x_conv)
        dilated_out = self.relu(dilated_out)
        
        # 转换回 [batch_size, seq_len, hidden_dim]
        dilated_out = dilated_out.permute(0, 2, 1)
        
        # Lambda层
        lambda_out = self.lambda_layer(dilated_out)
        
        # Dropout
        dropout_out = self.dropout(lambda_out)
        
        # 转换回卷积格式
        dropout_out = dropout_out.permute(0, 2, 1)
        
        # 1x1卷积
        conv_out = self.conv1x1(dropout_out)
        
        # 转换回原始格式并添加残差连接
        out = conv_out.permute(0, 2, 1) + x
        
        return out

# 级联TCC块集成器
class CascadedTCCEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        # 论文中使用指数增长的膨胀系数: [1, 2, 4, 8, 16]
        self.init_conv = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.tcc1 = TCCBlock(hidden_dim, hidden_dim, dilation=1, kernel_size=2)
        self.tcc2 = TCCBlock(hidden_dim, hidden_dim, dilation=2, kernel_size=2)
        self.tcc3 = TCCBlock(hidden_dim, hidden_dim, dilation=4, kernel_size=2)
        self.tcc4 = TCCBlock(hidden_dim, hidden_dim, dilation=8, kernel_size=2)
        self.tcc5 = TCCBlock(hidden_dim, hidden_dim, dilation=16, kernel_size=2)
        
        # 初始化权重
        nn.init.xavier_uniform_(self.init_conv.weight)
        nn.init.zeros_(self.init_conv.bias)
        
    def forward(self, x):
        # 输入形状: [batch_size, seq_len, input_dim]
        x = x.permute(0, 2, 1)  # [batch_size, input_dim, seq_len]
        x = self.init_conv(x)
        x = x.permute(0, 2, 1)  # [batch_size, seq_len, hidden_dim]
        
        # 级联TCC块
        x1 = self.tcc1(x)
        x2 = self.tcc2(x1)
        x3 = self.tcc3(x2)
        x4 = self.tcc4(x3)
        x5 = self.tcc5(x4)
        
        # 添加残差连接
        out = x + x1 + x2 + x3 + x4 + x5
        
        return out

# 损失切换机制中的GCIM损失
class GCIMLoss(nn.Module):
    def __init__(self, alpha=2.0, beta=0.14):
        super().__init__()
        self.alpha = alpha  # 形状参数
        self.beta = beta    # 带宽参数
        
    def forward(self, pred, target):
        # 计算广义高斯密度在0处的值 (G_alpha,beta(0))
        g_zero = self.alpha / (2 * self.beta * math.gamma(1/self.alpha))
        
        # 计算误差
        error = pred - target
        
        # 计算广义高斯密度
        g_error = self.alpha / (2 * self.beta * math.gamma(1/self.alpha)) * \
                  torch.exp(-(torch.abs(error) / self.beta) ** self.alpha)
        
        # 计算广义相关熵损失 LGCIM = G_alpha,beta(0) - V_alpha,beta(X, Y)
        loss = g_zero - torch.mean(g_error)
        
        return loss

# 实现论文中的损失切换机制
class LossSwitchMechanism(nn.Module):
    def __init__(self, alpha=2.0, beta=0.14, k0=5, total_epochs=200):
        super().__init__()
        self.mse_loss = nn.MSELoss()
        self.gcim_loss = GCIMLoss(alpha, beta)
        self.k0 = k0  # 使用好数据的预训练轮数
        self.total_epochs = total_epochs
        
    def forward(self, pred, target, epoch):
        # 计算权重 ω(k) = 1 / (1 + e^(M(k-k0-ε)))
        # 这里简化为根据epoch选择损失函数
        if epoch <= self.k0:
            # 前k0轮使用MSE损失
            loss = self.mse_loss(pred, target)
        else:
            # 之后使用GCIM损失
            loss = self.gcim_loss(pred, target)
            
        return loss

# 时间感知LSTM模型
class TemporalAwareLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1, num_layers=2):
        super().__init__()
        self.tcc_encoder = CascadedTCCEncoder(input_dim, hidden_dim)
        
        # LSTM层
        self.lstm = nn.LSTM(
            hidden_dim, 
            hidden_dim, 
            num_layers=num_layers, 
            batch_first=True,
            bidirectional=False
        )
        
        # 输出映射
        self.output_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # 初始化LSTM
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
        
        # 初始化输出层
        for m in self.output_layer:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        # TCC特征提取
        tcc_features = self.tcc_encoder(x)
        
        # LSTM处理
        lstm_out, _ = self.lstm(tcc_features)
        
        # 输出层
        output = self.output_layer(lstm_out).squeeze(-1)
        
        return output

# 完整的流量预测模型
class TrafficFlowLSTM(nn.Module):
    def __init__(self, num_grids=5000, input_dim=12, hidden_dim=128, seq_length=168):
        super().__init__()
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        self.time_projection = nn.Linear(input_dim, hidden_dim)
        
        # 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.Linear(3*hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.LayerNorm(hidden_dim)
        )
        
        # 时间感知LSTM
        self.temporal_lstm = TemporalAwareLSTM(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim
        )
        
        # 初始化权重
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)
        
        for m in self.feature_fusion:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, grid_ids, time_features, poi_features):
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)
        poi_emb = self.poi_encoder(poi_features)
        
        time_emb = self.time_projection(time_features)
        
        # 为每个时间步扩展grid和poi嵌入
        batch_size = grid_ids.size(0)
        seq_len = time_features.size(1)
        grid_emb = grid_emb.unsqueeze(1).expand(-1, seq_len, -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        # 特征融合
        combined = torch.cat([time_emb, grid_emb, poi_emb], dim=-1)
        fused_features = self.feature_fusion(combined)
        
        # 时间感知LSTM
        predictions = self.temporal_lstm(fused_features)
        
        return predictions

def compute_metrics(pred, target):
    mse = F.mse_loss(pred, target)
    mae = F.l1_loss(pred, target)
    rmse = torch.sqrt(mse)
    
    # 计算PCC（皮尔逊相关系数）
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    if len(pred_flat) < 2 or torch.std(pred_flat) == 0 or torch.std(target_flat) == 0:
        pcc = 0.0
    else:
        pcc_matrix = torch.corrcoef(torch.stack([pred_flat, target_flat]))
        pcc = pcc_matrix[0, 1].item()
        pcc = 0.0 if torch.isnan(torch.tensor(pcc)) else pcc
    
    return mse.item(), mae.item(), rmse.item(), pcc

def train_model(model, train_set, good_train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=16, k0=5):
    try:
        # 添加日志文件路径
        log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/loss_switch_LSTM_log.txt'
        # 设定模型保存路径
        best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/loss_switch_LSTM/loss_switch_LSTM_best_model.pth'
        final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/loss_switch_LSTM/loss_switch_LSTM_final_model.pth'
        
        # 确保日志和模型保存目录存在
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
        
        open(log_file_path, 'w').close()  # 清空已有日志
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # 数据加载器
        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=2,
            drop_last=True
        )
        
        good_train_loader = DataLoader(
            good_train_set,
            batch_size=batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=2,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size*2,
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
        
        # 优化器
        optimizer = AdamW(
            model.parameters(),
            lr=5e-4,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 学习率调度器
        total_steps = len(train_loader) * epochs
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=1e-6
        )
        
        # 损失函数 - 使用损失切换机制
        loss_switch = LossSwitchMechanism(alpha=2.0, beta=0.14, k0=k0, total_epochs=epochs)
        
        best_val_mse = float('inf')
        
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            
            # 选择加载器 - 根据epoch切换
            current_loader = good_train_loader if epoch < k0 else train_loader
            
            # 训练阶段
            for batch_idx, batch in enumerate(current_loader):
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
                loss = loss_switch(pred, target, epoch)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item() * target.size(0)
            
            # 计算平均训练损失
            train_loss = total_loss / len(current_loader.dataset)
            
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
            val_mse, val_mae, val_rmse, val_pcc = compute_metrics(val_preds, val_targets)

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
            test_mse, test_mae, test_rmse, test_pcc = compute_metrics(test_preds, test_targets)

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
                dump({'inflow_scaler': inflow_scaler, 'poi_scaler': poi_scaler}, os.path.join(os.path.dirname(best_model_path), 'scalers.joblib'))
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
    train_set, good_train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    
    # 创建模型
    model = TrafficFlowLSTM(
        num_grids=5000,
        input_dim=12,  # 时间特征维度
        hidden_dim=128,
        seq_length=168
    )
    
    # 训练模型
    train_model(
        model=model,
        train_set=train_set,
        good_train_set=good_train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,
        batch_size=32,
        k0=10  # 预训练10个epoch
    )

if __name__ == "__main__":
    # 添加显存监控
    torch.cuda.empty_cache()
    
    # 执行前显存状态检查
    if torch.cuda.is_available():
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 