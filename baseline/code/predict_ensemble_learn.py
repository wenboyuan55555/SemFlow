import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import os
import matplotlib.pyplot as plt
from joblib import load
import pandas as pd

# 设置环境变量
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed(42)

# 载入原代码中的时间编码函数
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

# 复用从ensemble_learn.py中的模型定义
class GridEmbedding(torch.nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(num_grids, embed_dim)
        # 初始化权重，减少震荡
        torch.nn.init.xavier_uniform_(self.embedding.weight.data)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

class POIEncoder(torch.nn.Module):
    def __init__(self, poi_dim, hidden_dim):
        super().__init__()
        self.fc1 = torch.nn.Linear(poi_dim, hidden_dim*2)
        self.act1 = torch.nn.GELU()
        self.norm1 = torch.nn.LayerNorm(hidden_dim*2)
        self.drop1 = torch.nn.Dropout(0.1)
        self.fc2 = torch.nn.Linear(hidden_dim*2, hidden_dim)
        self.norm2 = torch.nn.LayerNorm(hidden_dim)
        
        # 初始化权重，减少震荡
        torch.nn.init.xavier_uniform_(self.fc1.weight)
        torch.nn.init.zeros_(self.fc1.bias)
        torch.nn.init.xavier_uniform_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)
        
    def forward(self, poi_feat):
        x = self.fc1(poi_feat)
        x = self.act1(x)
        x = self.norm1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        return self.norm2(x)

class FeatureFusion(torch.nn.Module):
    def __init__(self, hidden_dim, num_heads=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        encoder_layer = torch.nn.TransformerEncoderLayer(
            d_model=3 * hidden_dim,
            nhead=num_heads,
            dim_feedforward=3 * hidden_dim * 2,
            dropout=0.1,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = torch.nn.TransformerEncoder(
            encoder_layer, 
            num_layers=1
        )
        
        # 初始化时间投影
        self.time_projection = torch.nn.Linear(self.hidden_dim, self.hidden_dim)
        self.poi_projection = torch.nn.Linear(self.hidden_dim, self.hidden_dim)
        self.grid_projection = torch.nn.Linear(self.hidden_dim, self.hidden_dim)
        
        torch.nn.init.xavier_uniform_(self.time_projection.weight)
        torch.nn.init.zeros_(self.time_projection.bias)
        torch.nn.init.xavier_uniform_(self.poi_projection.weight)
        torch.nn.init.zeros_(self.poi_projection.bias)
        torch.nn.init.xavier_uniform_(self.grid_projection.weight)
        torch.nn.init.zeros_(self.grid_projection.bias)
        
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

class GRUModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.gru = torch.nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=False
        )
        self.output_proj = torch.nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                torch.nn.init.xavier_uniform_(param)
        torch.nn.init.xavier_uniform_(self.output_proj.weight)
        torch.nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        gru_out, _ = self.gru(x)
        # gru_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(gru_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class LSTMModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.lstm = torch.nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=False
        )
        self.output_proj = torch.nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                torch.nn.init.xavier_uniform_(param)
        torch.nn.init.xavier_uniform_(self.output_proj.weight)
        torch.nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        lstm_out, _ = self.lstm(x)
        # lstm_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(lstm_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class BiGRUModel(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, seq_length):
        super().__init__()
        self.gru = torch.nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim // 2,  # 双向所以隐藏维度减半
            num_layers=2,
            batch_first=True,
            dropout=0.1,
            bidirectional=True
        )
        self.output_proj = torch.nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                torch.nn.init.xavier_uniform_(param)
        torch.nn.init.xavier_uniform_(self.output_proj.weight)
        torch.nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, x):
        # x形状: [batch_size, seq_len, input_dim]
        gru_out, _ = self.gru(x)
        # gru_out形状: [batch_size, seq_len, hidden_dim]
        
        # 输出映射
        output = self.output_proj(gru_out).squeeze(-1)
        # output形状: [batch_size, seq_len]
        
        return output

class EnsembleTrafficFlowModel(torch.nn.Module):
    def __init__(self, num_grids=5000, hidden_dim=512, seq_length=168):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        
        # 特征编码和融合
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        self.time_projection = torch.nn.Linear(12, hidden_dim)
        self.fusion = FeatureFusion(hidden_dim)
        
        # 集成学习模型 - 论文中使用三个模型：GRU, LSTM, BiGRU
        self.gru_model = GRUModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        self.lstm_model = LSTMModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        self.bigru_model = BiGRUModel(input_dim=3*hidden_dim, hidden_dim=hidden_dim, seq_length=seq_length)
        
        # 集成权重（可学习参数）
        self.ensemble_weights = torch.nn.Parameter(torch.ones(3) / 3)
        
        # 初始化权重
        torch.nn.init.xavier_uniform_(self.time_projection.weight)
        torch.nn.init.zeros_(self.time_projection.bias)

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
        weights = torch.nn.functional.softmax(self.ensemble_weights, dim=0)
        
        # 加权组合三个模型的输出
        ensemble_out = (
            weights[0] * gru_out + 
            weights[1] * lstm_out + 
            weights[2] * bigru_out
        )
        
        return ensemble_out

def create_prediction_dataset():
    # 加载原始数据
    inflow = np.load('/home/wenby/experiment/Llama3.2/data/inflow.npy', allow_pickle=True)
    poi = np.load('/home/wenby/experiment/Llama3.2/data/poi.npy', allow_pickle=True)

    # 获取时间步和流量数据
    time_steps = inflow[0].astype(np.float32)
    raw_inflow = inflow[1:].astype(np.float32)
    raw_poi = poi[:, 2:].astype(np.float32)

    # 编码时间特征
    time_features = encode_time_steps(time_steps)
    
    # 目标网格ID（网格59和270）
    target_grid_ids = np.array([59, 270])
    
    return {
        'time_steps': time_steps,
        'time_features': time_features,
        'poi': raw_poi[target_grid_ids],
        'inflow': raw_inflow[target_grid_ids],
        'grid_ids': target_grid_ids
    }

def main():
    # 创建结果目录
    output_dir = '/home/wenby/experiment/Llama3.2/baseline/output/ensemble_learn'
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('/home/wenby/experiment/Llama3.2/baseline/output/data', exist_ok=True)
    
    # 设备设置
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    pred_data = create_prediction_dataset()
    time_steps = pred_data['time_steps']
    time_features = torch.tensor(pred_data['time_features'], dtype=torch.float32).to(device)
    poi_features = pred_data['poi']
    true_inflow = pred_data['inflow']
    grid_ids = pred_data['grid_ids']
    
    # 加载训练好的模型和缩放器
    model_path = '/home/wenby/experiment/Llama3.2/baseline/model/ensemble_learn/ensemble_learn_best_model.pth'
    scalers_path = '/home/wenby/experiment/Llama3.2/baseline/model/ensemble_learn/scalers.joblib'
    
    # 加载缩放器
    scalers = load(scalers_path)
    inflow_scaler = scalers['inflow_scaler']
    poi_scaler = scalers['poi_scaler']
    
    # 创建模型并加载权重
    model = EnsembleTrafficFlowModel(num_grids=5000, hidden_dim=512, seq_length=168)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 数据预处理
    scaled_poi = poi_scaler.transform(poi_features)
    
    # 预测
    with torch.no_grad():
        # 准备输入数据
        batch_grid_ids = torch.tensor(grid_ids, dtype=torch.long).to(device)
        batch_poi = torch.tensor(scaled_poi, dtype=torch.float32).to(device)
        
        # 预测
        predictions = model(batch_grid_ids, time_features.unsqueeze(0).expand(len(grid_ids), -1, -1), batch_poi)
        
        # 转换回CPU和numpy
        predictions = predictions.cpu().numpy()
        
        # 反向转换预测结果
        predictions_denorm = inflow_scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(predictions.shape)
        
    # 生成CSV结果
    results = []
    for i in range(len(time_steps)):
        results.append({
            'time_step': i,
            'grid_59': predictions_denorm[0, i],
            'grid_270': predictions_denorm[1, i]
        })
    
    # 将结果保存为CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv('/home/wenby/experiment/Llama3.2/baseline/output/data/ensemble_learn.csv', index=False)
    
    # 绘制预测结果与真实值的对比图
    for i, grid_id in enumerate(grid_ids):
        plt.figure(figsize=(12, 6))
        plt.plot(true_inflow[i], label='True Flow')
        plt.plot(predictions_denorm[i], label='Predicted Flow')
        plt.xlabel('Time Step')
        plt.ylabel('Flow')
        plt.title(f'Grid {grid_id} Traffic Flow Prediction')
        plt.legend()
        plt.grid(True)
        
        # 保存图像
        plt.savefig(f'/home/wenby/experiment/Llama3.2/baseline/output/ensemble_learn/grid_{grid_id}_prediction.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"预测完成，结果已保存到 /home/wenby/experiment/Llama3.2/baseline/output/data/ensemble_learn.csv")
    print(f"网格59和270的预测图已保存到 /home/wenby/experiment/Llama3.2/baseline/output/ensemble_learn/ 目录下")

if __name__ == "__main__":
    main() 