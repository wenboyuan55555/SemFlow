import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
import os
from joblib import dump
import random
import time
import datetime
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

# 设置只使用CUDA设备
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
    try:
        # 加载数据，如果有问题打印详细错误信息
        outflow_path = '/home/wenby/experiment/Llama3.2/data/inflow.npy'
        poi_path = '/home/wenby/experiment/Llama3.2/data/poi.npy'
        
        print(f"正在加载数据: {outflow_path}")
        if not os.path.exists(outflow_path):
            print(f"错误: 文件不存在 - {outflow_path}")
            return None, None, None, None, None
            
        outflow = np.load(outflow_path, allow_pickle=True)
        print(f"正在加载数据: {poi_path}")
        poi = np.load(poi_path, allow_pickle=True)
        
        # 输出数据形状，便于调试
        print(f"Outflow 数据形状: {outflow.shape}")
        
        if len(outflow) <= 1:
            print("错误: Outflow 数据为空或格式不正确")
            return None, None, None, None, None
        
        time_steps = outflow[0].astype(np.float32)
        raw_outflow = outflow[1:].astype(np.float32)
        raw_poi = poi[:, 2:].astype(np.float32)
        
        print(f"Time steps 长度: {len(time_steps)}, Raw outflow 形状: {raw_outflow.shape}")
        
        assert len(time_steps) == sequence_length, f"时间步长 {len(time_steps)} 与预期的 {sequence_length} 不匹配"

        grid_ids = np.arange(raw_outflow.shape[0])
        np.random.shuffle(grid_ids)
        train_size = int(0.7 * len(grid_ids))
        val_size = int(0.15 * len(grid_ids))
        
        train_ids = grid_ids[:train_size]
        val_ids = grid_ids[train_size:train_size+val_size]
        test_ids = grid_ids[train_size+val_size:]

        outflow_scaler = StandardScaler()
        outflow_scaler.fit(raw_outflow[train_ids].reshape(-1, 1))
        
        poi_scaler = StandardScaler()
        poi_scaler.fit(raw_poi[train_ids])

        norm_outflow = outflow_scaler.transform(raw_outflow.reshape(-1, 1)).reshape(raw_outflow.shape)
        norm_poi = poi_scaler.transform(raw_poi)

        train_dataset = CompleteTimeSeriesDataset(
            time_steps, norm_outflow[train_ids], norm_poi[train_ids], train_ids, sequence_length
        )
        val_dataset = CompleteTimeSeriesDataset(
            time_steps, norm_outflow[val_ids], norm_poi[val_ids], val_ids, sequence_length
        )
        test_dataset = CompleteTimeSeriesDataset(
            time_steps, norm_outflow[test_ids], norm_poi[test_ids], test_ids, sequence_length
        )
        
        print(f"数据集大小 - 训练: {len(train_dataset)}, 验证: {len(val_dataset)}, 测试: {len(test_dataset)}")
        return train_dataset, val_dataset, test_dataset, outflow_scaler, poi_scaler
    
    except Exception as e:
        print(f"加载数据时出错: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None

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

        # 添加差分特征
        features[-1].extend([
            diff1,
            trend_change
        ])
        prev_values.append(ts)
        
    return np.array(features, dtype=np.float32)

class CompleteTimeSeriesDataset(Dataset):
    def __init__(self, time_steps, outflow_data, poi_data, grid_ids, sequence_length=168):
        self.time_steps = time_steps
        self.time_features = encode_time_steps(time_steps)
        self.outflow_data = outflow_data
        self.poi_data = poi_data
        self.grid_ids = grid_ids
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.grid_ids)

    def __getitem__(self, idx):
        grid_idx = idx
        grid_id = self.grid_ids[grid_idx]
        grid_outflow = self.outflow_data[grid_idx]
        grid_poi = self.poi_data[grid_idx]
        
        return {
            "grid_id": torch.tensor(grid_id, dtype=torch.long),
            "time_features": torch.tensor(self.time_features, dtype=torch.float32),
            "poi": torch.tensor(grid_poi, dtype=torch.float32),
            "target_outflow": torch.tensor(grid_outflow, dtype=torch.float32)
        }

# 根据论文中的A*算法结构设计Generator
class Generator(nn.Module):
    def __init__(self, time_feat_dim=12, poi_dim=14, hidden_dim=128, seq_length=168, num_grids=5000):
        super().__init__()
        
        # Grid Embedding
        self.grid_embedding = nn.Embedding(num_grids, hidden_dim)
        
        # POI Encoder
        self.poi_encoder = nn.Sequential(
            nn.Linear(poi_dim, hidden_dim*2),
            nn.GELU(),
            nn.LayerNorm(hidden_dim*2),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 时间特征投影
        self.time_projection = nn.Linear(time_feat_dim, hidden_dim)
        
        # 观察成本网络 - 论文中的attention-based network
        self.observed_cost_network = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 自注意力机制 - 增强潜在移动状态
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # 期望成本网络 - 论文中的GAT-based network
        self.expected_cost_fc = nn.Sequential(
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.GELU(),
            nn.Linear(hidden_dim//2, 1)
        )
        
        # 第一阶段生成区域轨迹 - 生成器输出
        self.stage1_decoder = nn.Sequential(
            nn.Linear(hidden_dim*3, hidden_dim*2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 第二阶段生成连续轨迹 - 序列解码器
        self.stage2_decoder = nn.LSTM(
            input_size=hidden_dim*3,
            hidden_size=hidden_dim*2,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim*2),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.xavier_uniform_(m.weight)
                
    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        seq_len = time_features.size(1)
        
        # 嵌入和编码
        grid_emb = self.grid_embedding(grid_ids)  # [batch_size, hidden_dim]
        poi_emb = self.poi_encoder(poi_features)  # [batch_size, hidden_dim]
        time_emb = self.time_projection(time_features)  # [batch_size, seq_len, hidden_dim]
        
        # 扩展grid和poi嵌入以匹配时间序列长度
        grid_emb = grid_emb.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, hidden_dim]
        poi_emb = poi_emb.unsqueeze(1).expand(-1, seq_len, -1)    # [batch_size, seq_len, hidden_dim]
        
        # 第一阶段: 观察成本网络 (LSTM处理时间特征)
        lstm_out, _ = self.observed_cost_network(time_emb)  # [batch_size, seq_len, hidden_dim]
        
        # 应用自注意力来增强移动状态
        attn_out, _ = self.self_attention(lstm_out, lstm_out, lstm_out)
        enhanced_time_features = lstm_out + attn_out  # 残差连接
        
        # 第二阶段: 结合所有特征的期望成本估计
        combined_features = torch.cat([
            enhanced_time_features,  # 增强的时间特征
            grid_emb,  # 网格嵌入
            poi_emb    # POI特征
        ], dim=-1)  # [batch_size, seq_len, hidden_dim*3]
        
        # 使用第二阶段LSTM进行解码
        decoded_seq, _ = self.stage2_decoder(combined_features)
        
        # 生成流量预测
        flow_pred = self.output_proj(decoded_seq).squeeze(-1)  # [batch_size, seq_len]
        
        return flow_pred

# 根据论文设计Discriminator
class Discriminator(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, seq_length=168):
        super().__init__()
        
        # Sequential Discriminator (LSTM-based)
        self.sequential_disc = nn.Sequential(
            nn.Linear(seq_length, hidden_dim*2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim*2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 移动方向奖励 (Mobility Yaw Reward) - 使用CNN实现空间相似度评估
        self.mobility_yaw_disc = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim//2, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim//2, hidden_dim, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(hidden_dim * (seq_length // 4), hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(m.weight, gain=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
                    
    def forward(self, x):
        # 输入x形状：[batch_size, seq_length]
        batch_size = x.size(0)
        
        # 处理顺序判别器
        seq_score = self.sequential_disc(x)
        
        # 处理移动方向判别器
        x_unsqueezed = x.unsqueeze(1)  # [batch_size, 1, seq_length]
        mobility_score = self.mobility_yaw_disc(x_unsqueezed)
        
        # 组合得分 (论文中的R(T) = Rs(T) + Rm(T))
        combined_score = seq_score + mobility_score
        
        return combined_score

# 论文中提到的对抗损失函数
class GANLoss(nn.Module):
    def __init__(self, alpha=0.5, beta=0.3, gamma=0.2):
        super().__init__()
        self.alpha = alpha  # MSE权重
        self.beta = beta    # 对抗损失权重
        self.gamma = gamma  # 趋势一致性权重
        self.bce_loss = nn.BCELoss()
        
    def forward(self, pred, target, disc_fake=None, disc_real=None, is_generator=True):
        # 对抗损失
        if not is_generator:
            # 判别器损失模式 - 只计算对抗损失，不需要MSE和趋势损失
            if disc_fake is None or disc_real is None:
                raise ValueError("训练判别器时必须提供disc_fake和disc_real")
                
            # 判别器损失 - 希望能正确区分真假样本
            real_loss = -torch.log(disc_real).mean()
            fake_loss = -torch.log(1 - disc_fake).mean()
            adv_loss = real_loss + fake_loss
            return adv_loss
        else:
            # 生成器损失模式 - 需要计算所有损失
            if pred is None or target is None:
                raise ValueError("训练生成器时必须提供pred和target")
                
            # 基本MSE损失
            mse_loss = F.mse_loss(pred, target)
            
            # 序列趋势一致性损失 - 确保生成的时间序列变化趋势与真实数据相似
            pred_diff = pred[:, 1:] - pred[:, :-1]
            target_diff = target[:, 1:] - target[:, :-1]
            trend_loss = F.mse_loss(pred_diff, target_diff)
            
            if disc_fake is not None:
                # 生成器对抗损失 - 希望判别器将生成的样本判断为真
                adv_loss = -torch.log(disc_fake).mean()
                total_loss = self.alpha * mse_loss + self.beta * adv_loss + self.gamma * trend_loss
                return total_loss, mse_loss, adv_loss, trend_loss
            else:
                # 验证/测试模式 - 不需要对抗损失
                return self.alpha * mse_loss + self.gamma * trend_loss, mse_loss, torch.tensor(0.0), trend_loss

def compute_metrics(pred, target):
    """计算评估指标: MSE, MAE, PCC"""
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()
    
    # 计算PCC (Pearson Correlation Coefficient)
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    if torch.std(pred_flat) == 0 or torch.std(target_flat) == 0:
        pcc = 0.0
    else:
        pcc_matrix = torch.corrcoef(torch.stack([pred_flat, target_flat]))
        pcc = pcc_matrix[0, 1].item()
        # 处理异常值
        pcc = 0.0 if torch.isnan(torch.tensor(pcc)) else pcc
    
    return mse, mae, pcc

def train_model(model_G, model_D, train_set, val_set, test_set, outflow_scaler, poi_scaler, epochs=200, batch_size=16):
    # 配置训练参数
    log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/Two_Stage_GAN_log.txt'
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Two_Stage_GAN/Two_Stage_GAN_best_model.pth'
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Two_Stage_GAN/Two_Stage_GAN_final_model.pth'
    
    # 确保日志和模型保存目录存在
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    # 清空已有日志
    open(log_file_path, 'w').close()  
    
    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_G = model_G.to(device)
    model_D = model_D.to(device)
    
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
    optimizer_G = torch.optim.Adam(model_G.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(model_D.parameters(), lr=5e-5, betas=(0.5, 0.999))
    
    # 学习率调度器
    scheduler_G = CosineAnnealingLR(optimizer_G, T_max=epochs, eta_min=1e-6)
    scheduler_D = CosineAnnealingLR(optimizer_D, T_max=epochs, eta_min=1e-6)
    
    # 损失函数
    gan_loss = GANLoss().to(device)
    
    # 训练记录
    best_val_mse = float('inf')
    
    try:
        for epoch in range(epochs):
            model_G.train()
            model_D.train()
            
            # 训练统计
            total_g_loss = 0.0
            total_d_loss = 0.0
            total_mse_loss = 0.0
            
            # 训练阶段
            for batch_idx, batch in enumerate(train_loader):
                batch = {
                    k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                    else v.to(device) 
                    for k, v in batch.items()
                }
                
                # 确保目标数据存在
                if "target_outflow" not in batch:
                    print(f"错误: batch中没有target_outflow键。可用的键: {batch.keys()}")
                    continue
                
                real_flow = batch['target_outflow']
                
                # 验证数据是否正确
                if real_flow is None:
                    print("错误: real_flow是None")
                    continue
                    
                if real_flow.shape[0] == 0:
                    print("错误: real_flow的batch维度为0")
                    continue
                
                batch_size = real_flow.size(0)
                
                # ---------------------
                #  训练判别器
                # ---------------------
                optimizer_D.zero_grad()
                
                # 生成假样本
                try:
                    fake_flow = model_G(
                        batch['grid_id'],
                        batch['time_features'],
                        batch['poi']
                    )
                except Exception as e:
                    print(f"生成器前向传播出错: {str(e)}")
                    continue
                
                # 判别器前向传播
                try:
                    real_validity = model_D(real_flow)
                    fake_validity = model_D(fake_flow.detach())
                except Exception as e:
                    print(f"判别器前向传播出错: {str(e)}")
                    continue
                
                # 判别器损失
                d_loss = gan_loss(None, None, fake_validity, real_validity, is_generator=False)
                
                # 反向传播和优化
                d_loss.backward()
                optimizer_D.step()
                
                # ---------------------
                #  训练生成器
                # ---------------------
                optimizer_G.zero_grad()
                
                # 判别假样本
                fake_validity = model_D(fake_flow)
                
                # 生成器损失
                g_loss, mse_loss, adv_loss, trend_loss = gan_loss(fake_flow, real_flow, fake_validity, None, is_generator=True)
                
                # 反向传播和优化
                g_loss.backward()
                optimizer_G.step()
                
                # 统计损失
                total_g_loss += g_loss.item() * batch_size
                total_d_loss += d_loss.item() * batch_size
                total_mse_loss += mse_loss.item() * batch_size
            
            # 更新学习率
            scheduler_G.step()
            scheduler_D.step()
            
            # 计算平均损失
            avg_g_loss = total_g_loss / len(train_loader.dataset)
            avg_d_loss = total_d_loss / len(train_loader.dataset)
            avg_mse_loss = total_mse_loss / len(train_loader.dataset)
            
            # 验证阶段
            model_G.eval()
            val_preds = []
            val_targets = []
            
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: v.to(device, dtype=torch.float32) if v.is_floating_point() 
                        else v.to(device) 
                        for k, v in batch.items()
                    }
                    pred = model_G(
                        batch['grid_id'],
                        batch['time_features'],
                        batch['poi']
                    )
                    target = batch['target_outflow']
                    val_preds.append(pred.detach().cpu())
                    val_targets.append(target.detach().cpu())

            val_preds = torch.cat(val_preds)
            val_targets = torch.cat(val_targets)

            # 计算验证指标
            val_mse, val_mae, val_pcc = compute_metrics(val_preds, val_targets)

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
                    pred = model_G(
                        batch['grid_id'],
                        batch['time_features'],
                        batch['poi']
                    )
                    target = batch['target_outflow']
                    test_preds.append(pred.detach().cpu())
                    test_targets.append(target.detach().cpu())

            test_preds = torch.cat(test_preds)
            test_targets = torch.cat(test_targets)

            # 计算测试指标
            test_mse, test_mae, test_pcc = compute_metrics(test_preds, test_targets)

            # 记录日志
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_message = (
                f"[{timestamp}] Epoch {epoch+1}/{epochs}\n"
                f"Train Losses - G: {avg_g_loss:.4f}, D: {avg_d_loss:.4f}, MSE: {avg_mse_loss:.4f}\n"
                f"Val Metrics - MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, PCC: {val_pcc:.4f}\n"
                f"Test Metrics - MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, PCC: {test_pcc:.4f}\n"
                f"{'-'*50}\n"
            )

            with open(log_file_path, 'a') as log_file:
                log_file.write(log_message)

            # 打印结果
            print(f"\nEpoch {epoch+1}/{epochs}")
            print(f"Train Losses - G: {avg_g_loss:.4f}, D: {avg_d_loss:.4f}, MSE: {avg_mse_loss:.4f}")
            print(f"Validation MSE: {val_mse:.4f} | MAE: {val_mae:.4f} | PCC: {val_pcc:.4f}")
            print(f"Test MSE: {test_mse:.4f} | MAE: {test_mae:.4f} | PCC: {test_pcc:.4f}")
            
            # 保存最佳模型
            if val_mse < best_val_mse:
                best_val_mse = val_mse
                # 保存模型
                torch.save({
                    'generator_state_dict': model_G.state_dict(),
                    'discriminator_state_dict': model_D.state_dict()
                }, best_model_path)
                dump({'outflow_scaler': outflow_scaler, 'poi_scaler': poi_scaler}, 'scalers.joblib')
                print("保存最佳模型")

        # 保存最后一轮训练的模型
        torch.save({
            'generator_state_dict': model_G.state_dict(),
            'discriminator_state_dict': model_D.state_dict()
        }, final_model_path)
        print("保存最终模型")

    except Exception as e:
        error_msg = f"[{datetime.datetime.now()}] 训练出错: {str(e)}\n"
        with open(log_file_path, 'a') as log_file:
            log_file.write(error_msg)
        print(f"训练出错: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        completion_msg = f"[{datetime.datetime.now()}] 训练完成\n"
        with open(log_file_path, 'a') as log_file:
            log_file.write(completion_msg)
        print("训练完成")

def main():
    # 加载数据集
    train_set, val_set, test_set, outflow_scaler, poi_scaler = load_data()
    
    # 检查数据集是否正确加载
    if train_set is None or val_set is None or test_set is None:
        print("数据加载失败，无法继续训练")
        return
    
    # 创建模型实例
    generator = Generator(
        time_feat_dim=12,
        poi_dim=14,
        hidden_dim=128,
        seq_length=168,
        num_grids=5000
    )
    
    discriminator = Discriminator(
        input_dim=1,
        hidden_dim=128, 
        seq_length=168
    )
    
    # 训练模型
    train_model(
        model_G=generator,
        model_D=discriminator,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        outflow_scaler=outflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,
        batch_size=32
    )

if __name__ == "__main__":
    # 清空CUDA缓存
    torch.cuda.empty_cache()
    
    # 检查可用显存
    if torch.cuda.is_available():
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 