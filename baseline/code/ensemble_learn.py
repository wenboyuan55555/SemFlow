import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from sklearn.preprocessing import StandardScaler
from torch import nn
import os
from joblib import dump
import random
import datetime
import torch.nn.functional as F

# 设置只使用CUDA 0设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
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
        self.drop1 = nn.Dropout(0.1)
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
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=3 * hidden_dim,
            nhead=num_heads,
            dim_feedforward=3 * hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=1
        )
        
        # 初始化时间投影
        self.time_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.poi_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.grid_projection = nn.Linear(self.hidden_dim, self.hidden_dim)
        
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)
        nn.init.xavier_uniform_(self.poi_projection.weight)
        nn.init.zeros_(self.poi_projection.bias)
        nn.init.xavier_uniform_(self.grid_projection.weight)
        nn.init.zeros_(self.grid_projection.bias)
        
    def forward(self, time_emb, poi_emb, grid_emb):
        batch_size = time_emb.size(0)
        seq_len = time_emb.size(1)
        
        # 扩展grid_emb和poi_emb为序列长度
        grid_emb_expanded = grid_emb.unsqueeze(1).expand(-1, seq_len, -1)
        poi_emb_expanded = poi_emb.unsqueeze(1).expand(-1, seq_len, -1)
        
        # 先对每个特征进行投影
        time_emb = self.time_projection(time_emb)
        poi_emb = self.poi_projection(poi_emb_expanded)
        grid_emb = self.grid_projection(grid_emb_expanded)
        
        # 拼接所有特征
        fused_embedding = torch.cat([time_emb, poi_emb, grid_emb], dim=2)
        
        # 使用Transformer编码器进行特征融合
        fused_embedding = self.transformer_encoder(fused_embedding)
        
        return fused_embedding

class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=False
        )
        self.output_proj = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        gru_out, _ = self.gru(x)
        # gru_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(gru_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=False
        )
        self.output_proj = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        lstm_out, _ = self.lstm(x)
        # lstm_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(lstm_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class BiGRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim // 2,  # 双向所以隐藏维度减半
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True
        )
        self.output_proj = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        gru_out, _ = self.gru(x)
        # gru_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(gru_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class EnsembleTrafficFlowModel(nn.Module):
    def __init__(self, num_grids=5000, hidden_dim=512, seq_length=168):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        
        # 特征编码和融合
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        self.time_projection = nn.Linear(12, hidden_dim)
        self.fusion = FeatureFusion(hidden_dim)
        
        # 集成学习模型 - 论文中使用三个模型：GRU, LSTM, BiGRU
        self.gru_model = GRUModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        self.lstm_model = LSTMModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        self.bigru_model = BiGRUModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        
        # 集成权重（可学习参数）
        self.ensemble_weights = nn.Parameter(torch.ones(3) / 3)
        
        # 初始化权重
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)

    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        
        # 特征编码
        grid_emb = self.grid_embedding(grid_ids)
        poi_emb = self.poi_encoder(poi_features)
        time_emb = self.time_projection(time_features)
        
        # 特征融合
        fused_emb = self.fusion(time_emb, poi_emb, grid_emb)
        
        # 分别通过三个模型
        gru_out = self.gru_model(fused_emb)
        lstm_out = self.lstm_model(fused_emb)
        bigru_out = self.bigru_model(fused_emb)
        
        # 使用softmax确保权重之和为1
        weights = F.softmax(self.ensemble_weights, dim=0)
        
        # 加权组合三个模型的输出
        ensemble_out = (
            weights[0] * gru_out + 
            weights[1] * lstm_out + 
            weights[2] * bigru_out
        )
        
        return ensemble_out

class EnsembleLoss(nn.Module):
    """根据论文中的损失函数设计"""
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2):
        super().__init__()
        self.alpha = alpha  # MSE权重
        self.beta = beta    # MAE权重
        self.gamma = gamma  # 趋势一致性权重
        
    def forward(self, pred, target):
        # 基础损失计算 - 使用MSE和MAE组合
        mse_loss = F.mse_loss(pred, target, reduction='mean')
        mae_loss = F.l1_loss(pred, target, reduction='mean')
        
        # 趋势方向一致性损失
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        
        # 使用余弦相似度
        trend_cosine = F.cosine_embedding_loss(
            pred_diff, 
            target_diff,
            torch.ones(pred_diff.size(0), device=pred.device),
            reduction='mean'
        )
        
        # 组合损失
        combined_loss = (
            self.alpha * mse_loss + 
            self.beta * mae_loss + 
            self.gamma * trend_cosine
        )
        
        return combined_loss

def compute_metrics(pred, target):
    mse = F.mse_loss(pred, target)
    mae = F.l1_loss(pred, target)
    
    # 计算PCC
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    if torch.std(pred_flat) == 0 or torch.std(target_flat) == 0:
        pcc = torch.tensor(0.0, device=pred.device)
    else:
        pcc_matrix = torch.corrcoef(torch.stack([pred_flat, target_flat]))
        pcc = pcc_matrix[0, 1]
        if torch.isnan(pcc):
            pcc = torch.tensor(0.0, device=pred.device)
    
    return mse.item(), mae.item(), pcc.item()

def train_model(model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=16):
    try:
        # 添加日志文件路径
        log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/ensemble_learn_log.txt'
        # 设定模型保存路径
        best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ensemble_learn/ensemble_learn_best_model.pth'
        final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ensemble_learn/ensemble_learn_final_model.pth'
        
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
            lr=1e-4,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # 使用论文中的损失函数
        criterion = EnsembleLoss(alpha=0.6, beta=0.3, gamma=0.1)
        
        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-6
        )
        
        best_val_mse = float('inf')
        
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            
            # 训练阶段
            for batch_idx, batch in enumerate(train_loader):
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) 
                    for k, v in batch.items()
                }
                
                # 前向传播
                pred = model(
                    batch['grid_id'],
                    batch['time_features'],
                    batch['poi']
                )
                
                target = batch['target_inflow']
                loss = criterion(pred, target)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()
                
                total_loss += loss.item() * target.size(0)
            
            # 验证阶段
            model.eval()
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) 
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
            val_mse, val_mae, val_pcc = compute_metrics(val_preds, val_targets)
            val_rmse = np.sqrt(val_mse)

            # 测试阶段
            test_preds = []
            test_targets = []
            with torch.no_grad():
                for batch in test_loader:
                    batch = {
                        k: v.to(device, dtype=torch.float32) if v.is_floating_point() else v.to(device) 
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
            test_mse, test_mae, test_pcc = compute_metrics(test_preds, test_targets)
            test_rmse = np.sqrt(test_mse)

            # 计算平均损失
            train_loss = total_loss / len(train_loader.dataset)
            
            # 更新学习率
            scheduler.step()

            # 记录日志
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_message = (
                f"[{timestamp}] Epoch {epoch+1}/{epochs}\n"
                f"Train Loss: {train_loss:.4f}\n"
                f"Val Metrics - MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, RMSE: {val_rmse:.4f}, PCC: {val_pcc:.4f}\n"
                f"Test Metrics - MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, RMSE: {test_rmse:.4f}, PCC: {test_pcc:.4f}\n"
                f"Ensemble Weights: {F.softmax(model.ensemble_weights, dim=0).detach().cpu().numpy()}\n"
                f"{'-'*50}\n"
            )

            with open(log_file_path, 'a') as log_file:
                log_file.write(log_message)

            # 打印结果
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | RMSE: {val_rmse:.4f} | PCC: {val_pcc:.4f}")
            print(f"Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f} | PCC: {test_pcc:.4f}")
            print(f"Ensemble Weights: {F.softmax(model.ensemble_weights, dim=0).detach().cpu().numpy()}")
            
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
    
    # 创建集成学习模型实例
    model = EnsembleTrafficFlowModel(
        hidden_dim=512,
        seq_length=168
    )
    
    # 启动训练
    train_model(
        model=model,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,  # 训练200轮
        batch_size=16
    )

if __name__ == "__main__":
    # 清空CUDA缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 