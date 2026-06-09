import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from torch.optim import AdamW
from sklearn.preprocessing import StandardScaler
from torch import nn
import os
from joblib import dump
import random
import torch.nn.functional as F
import time
import datetime
from torch.optim.lr_scheduler import CosineAnnealingLR

# 设置只使用CUDA 0设备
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
        trend_change = 0.0

        # 计算波动特征
        if i >= 1:  # 当有至少一个前值时计算一阶差分
            diff1 = ts - prev_values[-1]
            
            if i >= 2:  # 当有至少两个前值时计算趋势变化
                diff2 = prev_values[-1] - prev_values[-2]
                trend_change = float(np.sign(diff1) != np.sign(diff2))

        # 添加特征
        features[-1].extend([
            diff1,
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

# TPLLM模型组件定义
class GridEmbedding(nn.Module):
    def __init__(self, num_grids, embed_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_grids, embed_dim)
        nn.init.xavier_uniform_(self.embedding.weight.data)
    
    def forward(self, grid_ids):
        return self.embedding(grid_ids)

class POIEncoder(nn.Module):
    def __init__(self, poi_dim, hidden_dim):
        super().__init__()
        self.fc = nn.Linear(poi_dim, hidden_dim)
        self.act = nn.ReLU()
        self.norm = nn.LayerNorm(hidden_dim)
        
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        
    def forward(self, poi_feat):
        x = self.fc(poi_feat)
        x = self.act(x)
        return self.norm(x)

class GraphConvLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(input_dim, output_dim))
        self.bias = nn.Parameter(torch.FloatTensor(output_dim))
        
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)
        
    def forward(self, x, adj):
        support = torch.matmul(x, self.weight)
        output = torch.matmul(adj, support)
        return output + self.bias

class SequenceEmbeddingLayer(nn.Module):
    """基于1D CNN的序列嵌入层，提取时间特征"""
    def __init__(self, input_dim, channels):
        super().__init__()
        self.conv1d = nn.Conv1d(input_dim, channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        # x: [batch_size, sequence_length, input_dim]
        x = x.permute(0, 2, 1)  # [batch_size, input_dim, sequence_length]
        x = self.conv1d(x)  # [batch_size, channels, sequence_length]
        x = F.relu(x)
        return x.permute(0, 2, 1)  # [batch_size, sequence_length, channels]

class GraphEmbeddingLayer(nn.Module):
    """基于GCN的图嵌入层，提取空间特征"""
    def __init__(self, input_dim, channels):
        super().__init__()
        self.gcn = GraphConvLayer(input_dim, channels)
        
    def forward(self, x, adj=None):
        # 在没有实际图结构时使用完全连接的伪图
        batch_size, seq_len, feat_dim = x.shape
        
        # 如果没有提供邻接矩阵，我们创建一个简单的自连接矩阵
        if adj is None:
            adj = torch.eye(batch_size, device=x.device)
            
        # 处理每个时间步的数据
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]  # [batch_size, feat_dim]
            h_t = self.gcn(x_t, adj)  # [batch_size, channels]
            outputs.append(h_t.unsqueeze(1))  # [batch_size, 1, channels]
            
        return torch.cat(outputs, dim=1)  # [batch_size, seq_len, channels]

class InputEmbedding(nn.Module):
    """TPLLM的输入嵌入模块，融合序列和图嵌入"""
    def __init__(self, time_dim, hidden_dim, graph_dim=None):
        super().__init__()
        self.seq_embedding = SequenceEmbeddingLayer(time_dim, hidden_dim)
        
        # 如果提供了图维度，则创建图嵌入层
        self.graph_dim = graph_dim
        if graph_dim is not None:
            self.graph_embedding = GraphEmbeddingLayer(graph_dim, hidden_dim)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
    def forward(self, time_features, grid_emb=None, adj=None):
        # 序列嵌入
        seq_emb = self.seq_embedding(time_features)
        
        # 如果提供了网格嵌入和图维度，则进行图嵌入
        if grid_emb is not None and self.graph_dim is not None:
            graph_emb = self.graph_embedding(grid_emb, adj)
            # 融合序列和图嵌入
            combined = seq_emb + graph_emb
        else:
            combined = seq_emb
            
        # 应用融合层
        return self.fusion(combined)

class LoRALayer(nn.Module):
    """低秩适应层，用于微调LLM"""
    def __init__(self, in_dim, out_dim, rank=4, alpha=8):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # 低秩分解矩阵
        self.lora_A = nn.Parameter(torch.zeros(in_dim, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_dim))
        
        # 取消投影层，不需要额外的线性变换
        self.projection = None
        
        # 初始化
        nn.init.normal_(self.lora_A, std=1/rank)
        nn.init.zeros_(self.lora_B)
        
    def forward(self, x, base_output):
        """
        x形状：[batch_size, seq_len, in_dim]
        base_output形状：[batch_size, seq_len, out_dim]
        """
        # LoRA计算，并确保输入维度匹配
        if x.size(-1) != self.in_dim:
            # 如果输入维度不匹配，则跳过LoRA直接返回base_output
            return base_output
            
        # 重塑x以便于矩阵乘法
        batch_size, seq_len = x.shape[0], x.shape[1]
        x_reshaped = x.reshape(-1, x.size(-1))  # [batch_size*seq_len, in_dim]
        
        # 应用低秩矩阵
        lora_output = torch.matmul(x_reshaped, self.lora_A)  # [batch_size*seq_len, rank]
        lora_output = torch.matmul(lora_output, self.lora_B)  # [batch_size*seq_len, out_dim]
        
        # 重塑回原始形状
        delta = lora_output.reshape(batch_size, seq_len, -1)  # [batch_size, seq_len, out_dim]
        
        # 应用缩放因子
        delta = delta * self.scaling
        
        return base_output + delta

class TPLLModel(nn.Module):
    """基于TPLLM框架的交通流预测模型"""
    def __init__(self, llm_backbone, num_grids=5000, hidden_dim=512, seq_length=168):
        super().__init__()
        self.backbone = llm_backbone
        self.hidden_dim = hidden_dim
        self.seq_length = seq_length
        
        self.llm_hidden_size = llm_backbone.config.hidden_size
        
        # 组件初始化
        self.grid_embedding = GridEmbedding(num_grids, hidden_dim)
        self.poi_encoder = POIEncoder(poi_dim=14, hidden_dim=hidden_dim)
        self.time_projection = nn.Linear(12, hidden_dim)
        
        # 输入嵌入
        self.input_embedding = InputEmbedding(time_dim=hidden_dim, hidden_dim=hidden_dim)
        
        # LLM投影层
        self.llm_proj_in = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, self.llm_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # 为LLM的前向传播添加LoRA适配
        self.lora_rank = 8
        self.lora_layers = nn.ModuleDict()
        # 为6个最后的Transformer层添加LoRA
        for i in range(6):
            # 只需要一个LoRA层用于每个Transformer层
            self.lora_layers[f'layer_{i}'] = LoRALayer(
                self.llm_hidden_size, self.llm_hidden_size, 
                rank=self.lora_rank
            )
        
        # LLM输出投影
        self.llm_proj_out = nn.Sequential(
            nn.Linear(self.llm_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.LayerNorm(hidden_dim)
        )
        
        # 输出层 - 直接预测序列
        self.output_layer = nn.Linear(hidden_dim, 1)
        
        # 初始化权重
        nn.init.xavier_uniform_(self.time_projection.weight)
        nn.init.zeros_(self.time_projection.bias)
        
        # 初始化各组件线性层
        for module in [self.llm_proj_in, self.llm_proj_out]:
            for m in module:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        
        # 初始化输出层
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
    
    def forward(self, grid_ids, time_features, poi_features):
        batch_size = grid_ids.size(0)
        
        # 获取嵌入
        grid_emb = self.grid_embedding(grid_ids)
        poi_emb = self.poi_encoder(poi_features)
        time_emb = self.time_projection(time_features)
        
        # 扩展grid_emb和poi_emb以匹配时间维度
        grid_emb = grid_emb.unsqueeze(1).expand(-1, time_emb.size(1), -1)
        poi_emb = poi_emb.unsqueeze(1).expand(-1, time_emb.size(1), -1)
        
        # 组合时间特征和POI/网格特征
        combined_features = time_emb + grid_emb + poi_emb
        
        # 使用输入嵌入层处理
        embedded = self.input_embedding(combined_features)
        
        # 投影到LLM输入空间
        llm_inputs = self.llm_proj_in(embedded)
        
        # 使用自定义前向传播应用LoRA
        hidden_states = llm_inputs
        
        # 存储每层的注意力输出
        attention_outputs = []
        
        # 自定义LLM前向传播
        for i, layer in enumerate(self.backbone.model.layers):
            # 原始层的自注意力计算
            attn = layer.self_attn
            
            # 获取输入投影
            q = attn.q_proj(hidden_states)
            k = attn.k_proj(hidden_states)
            v = attn.v_proj(hidden_states)
            
            # 对最后6层应用LoRA
            if i >= len(self.backbone.model.layers) - 6:
                lora_idx = i - (len(self.backbone.model.layers) - 6)
                # 我们直接将LoRA应用于注意力输出，而不是q和k
                attn_output = self.lora_layers[f'layer_{lora_idx}'](hidden_states, attn_output)
            
            # 重整张量形状为注意力计算格式
            q = q.view(batch_size, -1, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = k.view(batch_size, -1, attn.num_heads, attn.head_dim).transpose(1, 2)
            v = v.view(batch_size, -1, attn.num_heads, attn.head_dim).transpose(1, 2)
            
            # 计算注意力分数
            attn_weights = torch.matmul(q, k.transpose(-1, -2)) / (attn.head_dim ** 0.5)
            attn_weights = F.softmax(attn_weights, dim=-1)
            
            # 应用注意力
            attn_output = torch.matmul(attn_weights, v)
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.view(batch_size, -1, attn.num_heads * attn.head_dim)
            attn_output = attn.o_proj(attn_output)
            
            # 应用前馈网络
            hidden_states = attn_output + hidden_states  # 残差连接
            hidden_states = layer.post_attention_layernorm(hidden_states)
            
            # MLP部分保持不变
            mlp_output = layer.mlp(hidden_states)
            hidden_states = mlp_output + hidden_states  # 残差连接
            hidden_states = layer.input_layernorm(hidden_states)
            
            attention_outputs.append(hidden_states)
        
        # 使用最后一层的输出
        llm_output = attention_outputs[-1]
        
        # 投影回模型空间
        output_features = self.llm_proj_out(llm_output)
        
        # 输出层生成预测
        predictions = self.output_layer(output_features).squeeze(-1)
        
        return predictions

def compute_metrics(pred, target):
    """计算评估指标"""
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()
    
    # 计算PCC
    pred_flat = pred.reshape(-1)
    target_flat = target.reshape(-1)
    
    if torch.std(pred_flat) == 0 or torch.std(target_flat) == 0:
        pcc = 0.0
    else:
        pcc_matrix = torch.corrcoef(torch.stack([pred_flat, target_flat]))
        pcc = pcc_matrix[0, 1].item() if not torch.isnan(pcc_matrix[0, 1]) else 0.0
    
    return mse, mae, pcc

def train_model(model, train_set, val_set, test_set, inflow_scaler, poi_scaler, epochs=200, batch_size=16):
    """训练模型"""
    # 日志和模型路径
    log_file_path = '/home/wenby/experiment/Llama3.2/original/logs/TPLLM_log.txt'
    best_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TPLLM/TPLLM_best_model.pth'
    final_model_path = '/home/wenby/experiment/Llama3.2/baseline/model/TPLLM/TPLLM_final_model.pth'
    
    # 确保目录存在
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
    
    # 清空日志
    open(log_file_path, 'w').close()
    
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
    
    # 优化器和调度器
    optimizer_grouped_parameters = [
        {"params": [p for n, p in model.named_parameters() if 'backbone' not in n and 'lora_layers' not in n], "lr": 1e-4},
        {"params": [p for n, p in model.lora_layers.named_parameters()], "lr": 2e-5}
    ]
    
    optimizer = AdamW(
        optimizer_grouped_parameters,
        weight_decay=0.01,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # 使用L1损失(MAE)作为主要损失函数，与TPLLM论文一致
    criterion = nn.L1Loss()
    
    # 余弦退火调度器
    total_steps = len(train_loader) * epochs
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=1e-6
    )
    
    best_val_mse = float('inf')
    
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
            loss = criterion(pred, target)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item() * target.size(0)
        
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
        
        # 计算平均损失
        train_loss = total_loss / len(train_loader.dataset)
        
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
        
        # 保存最佳模型
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            torch.save(model.state_dict(), best_model_path)
            dump({'inflow_scaler': inflow_scaler, 'poi_scaler': poi_scaler}, 'scalers.joblib')
            print("保存最佳模型")
    
    # 保存最终模型
    torch.save(model.state_dict(), final_model_path)
    print("保存最终模型")

def main():
    # 加载数据集
    train_set, val_set, test_set, inflow_scaler, poi_scaler = load_data()
    
    # 模型配置
    config = AutoConfig.from_pretrained('/home/wenby/experiment/Llama3.2/model')
    config.update({
        "torch_dtype": torch.float32
    })
    
    # 加载LLM
    backbone = AutoModelForCausalLM.from_pretrained(
        '/home/wenby/experiment/Llama3.2/model',
        config=config,
        device_map={'': 0}
    )
    
    # 冻结LLM参数
    for param in backbone.parameters():
        param.requires_grad = False
    
    # 创建TPLLM模型
    tpllm_model = TPLLModel(
        backbone,
        hidden_dim=512,
        seq_length=168
    )
    
    # 训练模型 - 200轮训练，不提前停止
    train_model(
        model=tpllm_model,
        train_set=train_set,
        val_set=val_set,
        test_set=test_set,
        inflow_scaler=inflow_scaler,
        poi_scaler=poi_scaler,
        epochs=200,
        batch_size=8
    )

if __name__ == "__main__":
    # 清理显存
    torch.cuda.empty_cache()
    
    # 显示可用显存
    if torch.cuda.is_available():
        print(f"可用显存: {torch.cuda.mem_get_info()[0]/1024**2:.2f} MB")
    
    main() 