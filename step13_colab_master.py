import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import os
import time
from torch.utils.data import TensorDataset, DataLoader

# ==============================================================================
# [설정] Colab 환경 및 하이퍼파라미터 세팅
# ==============================================================================
# Colab의 구글 드라이브 마운트 경로를 기본으로 세팅 (로컬 테스트 시 경로 수정 가능)
DATA_PATH = "/content/drive/MyDrive/EKG_Generator/ptbxl_12lead_tensor.npy"
SAVE_PATH = "/content/drive/MyDrive/EKG_Generator/ecg_diffusion_master.pth"

BATCH_SIZE = 128      # Colab GPU(V100/A100)의 광활한 VRAM을 꽉 채우기 위한 세팅
NUM_EPOCHS = 5000     # 진정한 SOTA 모델을 깎기 위한 무식한 반복 횟수
LEARNING_RATE = 1e-4

# GPU 최우선 할당, 없으면 MPS, 다 없으면 CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"🔥 [VRAM 폭발] NVIDIA GPU가 활성화되었습니다: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("🍏 Apple M1 GPU(MPS)가 활성화되었습니다.")
else:
    device = torch.device("cpu")
    print("⚠️ 경고: CPU 모드입니다. 학습이 매우 느릴 수 있습니다.")

# ==============================================================================
# 1. 모델 아키텍처 (1D-Diffusion UNet)
# ==============================================================================
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, time):
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()
    def forward(self, x, t):
        time_emb = self.mlp(t)[(..., ) + (None, )]
        return self.relu(self.bn(self.conv(x) + time_emb))

class ECGDiffusionUNet(nn.Module):
    def __init__(self, channels=12, time_emb_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim), nn.ReLU()
        )
        self.down1 = ConvBlock(channels, 64, time_emb_dim)
        self.pool1 = nn.MaxPool1d(2)
        self.down2 = ConvBlock(64, 128, time_emb_dim)
        self.bot = ConvBlock(128, 128, time_emb_dim)
        self.up1 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1)
        self.up_block1 = ConvBlock(128, 64, time_emb_dim)
        self.out = nn.Conv1d(64, channels, kernel_size=1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        d1 = self.down1(x, t)
        d2 = self.down2(self.pool1(d1), t)
        bot = self.bot(d2, t)
        u1 = self.up1(bot)
        out = self.up_block1(torch.cat([u1, d1], dim=1), t)
        return self.out(out)

# ==============================================================================
# 2. 데이터 로드 및 노이즈 스케줄러 세팅
# ==============================================================================
print(f"📂 데이터를 메모리에 적재합니다... (경로: {DATA_PATH})")
if os.path.exists(DATA_PATH):
    data_array = np.load(DATA_PATH)
    data_array = data_array / (np.max(np.abs(data_array)) + 1e-5) # 스케일링
    print(f"✅ 리얼 데이터 {len(data_array)}개 적재 완료.")
else:
    print("⚠️ 데이터 파일을 찾을 수 없습니다. 테스트용 더미 데이터를 생성합니다.")
    data_array = np.random.randn(500, 12, 1000).astype(np.float32)

dataset = TensorDataset(torch.tensor(data_array))
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

model = ECGDiffusionUNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.MSELoss()

timesteps = 1000
betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)

# ==============================================================================
# 3. 메인 훈련 루프 (Colab 장기 실행 최적화)
# ==============================================================================
print("\n🚀 [Diffusion 모델 본 학습 시작] Colab GPU를 풀가동합니다!")
start_time = time.time()

for epoch in range(NUM_EPOCHS):
    epoch_loss = 0
    model.train()
    
    for batch_idx, (x_0,) in enumerate(dataloader):
        x_0 = x_0.to(device)
        b_size = x_0.size(0)
        
        t = torch.randint(0, timesteps, (b_size,), device=device).long()
        noise = torch.randn_like(x_0)
        
        sqrt_alphas_cumprod_t = torch.sqrt(alphas_cumprod[t])[:, None, None]
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1. - alphas_cumprod[t])[:, None, None]
        
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        predicted_noise = model(x_t, t)
        loss = criterion(predicted_noise, noise)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    avg_loss = epoch_loss / len(dataloader)
    
    # 50 에포크마다 진행 상황 출력 및 체크포인트 자동 저장 (Colab 끊김 방지)
    if (epoch + 1) % 50 == 0 or epoch == 0:
        elapsed = (time.time() - start_time) / 60
        print(f"[Epoch {epoch+1:04d}/{NUM_EPOCHS}] 📉 Loss: {avg_loss:.6f} | 경과 시간: {elapsed:.1f}분")
        
        # 구글 드라이브에 안전하게 모델 뇌 백업
        os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        torch.save(model.state_dict(), SAVE_PATH)

print(f"🎉 기나긴 훈련이 종료되었습니다! 최종 모델이 '{SAVE_PATH}'에 저장되었습니다.")