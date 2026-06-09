import numpy as np
import torch
from torch.utils.data import Dataset
import os
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
from sklearn.preprocessing import StandardScaler

# 设置随机种子确保结果可复现
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 设置只使用CUDA设备
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# 编码时间步函数，与训练代码相同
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

# 定义生成器模型结构，与训练时相同
class Generator(torch.nn.Module):
    def __init__(self, time_feat_dim=12, poi_dim=14, hidden_dim=128, seq_length=168, num_grids=5000):
        super().__init__()
        
        # Grid Embedding
        self.grid_embedding = torch.nn.Embedding(num_grids, hidden_dim)
        
        # POI Encoder
        self.poi_encoder = torch.nn.Sequential(
            torch.nn.Linear(poi_dim, hidden_dim*2),
            torch.nn.GELU(),
            torch.nn.LayerNorm(hidden_dim*2),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim*2, hidden_dim),
            torch.nn.LayerNorm(hidden_dim)
        )
        
        # 时间特征投影
        self.time_projection = torch.nn.Linear(time_feat_dim, hidden_dim)
        
        # 观察成本网络 - 论文中的attention-based network
        self.observed_cost_network = torch.nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        
        # 自注意力机制 - 增强潜在移动状态
        self.self_attention = torch.nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # 期望成本网络 - 论文中的GAT-based network
        self.expected_cost_fc = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim*2, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim, hidden_dim//2),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim//2, 1)
        )
        
        # 第一阶段生成区域轨迹 - 生成器输出
        self.stage1_decoder = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim*3, hidden_dim*2),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim*2, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_dim, 1)
        )
        
        # 第二阶段生成连续轨迹 - 序列解码器
        self.stage2_decoder = torch.nn.LSTM(
            input_size=hidden_dim*3,
            hidden_size=hidden_dim*2,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )
        self.output_proj = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_dim*2),
            torch.nn.Linear(hidden_dim*2, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_dim, 1)
        )
        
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

def main():
    # 设置设备
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 目标网格ID
    target_grids = [59, 270]
    
    # 加载数据
    print("加载数据...")
    outflow_path = '/home/wenby/experiment/Llama3.2/data/inflow.npy'
    poi_path = '/home/wenby/experiment/Llama3.2/data/poi.npy'
    
    outflow = np.load(outflow_path, allow_pickle=True)
    poi = np.load(poi_path, allow_pickle=True)
    
    time_steps = outflow[0].astype(np.float32)
    raw_outflow = outflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)
    
    # 加载标准化器
    try:
        scalers = load('/home/wenby/experiment/Llama3.2/baseline/model/Two_Stage_GAN/scalers.joblib')
        outflow_scaler = scalers['outflow_scaler']
        poi_scaler = scalers['poi_scaler']
    except:
        # 如果没有找到保存的标准化器，则创建新的
        print("未找到保存的标准化器，创建新的标准化器...")
        outflow_scaler = StandardScaler()
        outflow_scaler.fit(raw_outflow.reshape(-1, 1))
        
        poi_scaler = StandardScaler()
        poi_scaler.fit(raw_poi)
    
    # 标准化目标网格的POI数据
    norm_poi = poi_scaler.transform(raw_poi)
    
    # 编码时间特征
    time_features = encode_time_steps(time_steps)
    
    # 创建模型实例
    print("创建模型...")
    model = Generator(
        time_feat_dim=12,
        poi_dim=14,
        hidden_dim=128,
        seq_length=168, 
        num_grids=5000
    ).to(device)
    
    # 加载训练好的模型权重
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/Two_Stage_GAN/Two_Stage_GAN_best_model.pth'
    print(f"加载模型权重: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['generator_state_dict'])
    model.eval()
    
    # 准备预测结果存储
    results = {'time_step': list(range(168))}
    
    # 获取真实值，用于对比图
    real_values = {}
    for grid_id in target_grids:
        real_values[f'grid_{grid_id}'] = raw_outflow[grid_id]
    
    # 对每个目标网格进行预测
    print("执行预测...")
    for grid_id in target_grids:
        # 准备输入数据
        grid_tensor = torch.tensor([grid_id], dtype=torch.long).to(device)
        time_tensor = torch.tensor(time_features, dtype=torch.float32).unsqueeze(0).to(device)
        poi_tensor = torch.tensor(norm_poi[grid_id], dtype=torch.float32).unsqueeze(0).to(device)
        
        # 执行预测
        with torch.no_grad():
            pred_flow = model(grid_tensor, time_tensor, poi_tensor)
            
        # 将预测结果转换回原始尺度
        pred_flow_np = pred_flow.cpu().numpy().reshape(-1, 1)
        pred_flow_denorm = outflow_scaler.inverse_transform(pred_flow_np).flatten()
        
        # 保存预测结果
        results[f'grid_{grid_id}'] = pred_flow_denorm
    
    # 将结果保存为CSV文件
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/data'
    os.makedirs(output_dir, exist_ok=True)
    output_path = f'{output_dir}/Two_Stage_GAN.csv'
    
    print(f"保存预测结果到: {output_path}")
    pd.DataFrame(results).to_csv(output_path, index=False)
    
    # 生成对比图
    print("生成对比图...")
    plot_dir = '/home/wenby/experiment/Llama3.2/baseline/output/Two_Stage_GAN'
    os.makedirs(plot_dir, exist_ok=True)
    
    for grid_id in target_grids:
        plt.figure(figsize=(12, 6))
        plt.plot(results['time_step'], real_values[f'grid_{grid_id}'], label='Ground Truth', marker='o', markersize=4)
        plt.plot(results['time_step'], results[f'grid_{grid_id}'], label='Prediction', marker='x', markersize=4)
        plt.title(f'Grid {grid_id} Traffic Flow Prediction')
        plt.xlabel('Time Step')
        plt.ylabel('Traffic Flow')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        
        # 保存图像
        plt.savefig(f'{plot_dir}/grid_{grid_id}_prediction.png', dpi=300)
        plt.close()
    
    print("预测完成!")

if __name__ == "__main__":
    main() 