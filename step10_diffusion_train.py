import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import os
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------
# 1. 디바이스 및 하이퍼파라미터 세팅 (Colab & M1 호환)
# ---------------------------------------------------------
# Colab에서는 'cuda', 로컬 맥미니에서는 'mps'를 자동으로 잡음
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("🔥 고성능 NVIDIA GPU(CUDA)가 감지되었습니다. 풀 액셀을 밟습니다!")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("🍏 Apple M1 GPU(MPS)가 감지되었습니다.")
else:
    device = torch.device("cpu")

batch_size = 64     # Colab T4 GPU 기준 64~128 권장 (M1 로컬 테스트시는 16으로 수정)
num_epochs = 1000   # 본 학습은 최소 수백 에포크 필요
learning_rate = 1e-4

# ---------------------------------------------------------
# 2. 전처리된 데이터 로드 (.npy)
# ---------------------------------------------------------
data_path = "ptbxl_12lead_tensor.npy"
print(f"📂 '{data_path}' 데이터를 메모리에 올리는 중...")

if os.path.exists(data_path):
    data_array = np.load(data_path)
    # 데이터 스케일링: 파형을 대략 -1 ~ 1 사이로 정규화 (Diffusion 학습의 핵심)
    data_array = data_array / (np.max(np.abs(data_array)) + 1e-5) 
else:
    print("⚠️ .npy 파일을 찾을 수 없어 로컬 테스트용 더미 데이터를 100개만 생성합니다.")
    data_array = np.random.randn(100, 12, 1000).astype(np.float32)

dataset = TensorDataset(torch.tensor(data_array))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
print(f"✅ 데이터 로드 완료! 총 배치 개수: {len(dataloader)}")

# ---------------------------------------------------------
# 3. 모델 아키텍처 (Step 9의 UNet 이식)
# ---------------------------------------------------------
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

model = ECGDiffusionUNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.MSELoss() # 평균 제곱 오차 (노이즈 예측용)

# ---------------------------------------------------------
# 4. Diffusion 노이즈 스케줄러 세팅
# ---------------------------------------------------------
timesteps = 1000
# 0.0001부터 0.02까지 서서히 노이즈의 강도를 높여감 (Linear Schedule)
betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0) # 누적 알파 값 (한 번에 특정 시점의 노이즈를 계산하기 위함)

# ---------------------------------------------------------
# 5. 본 학습 (Training Loop)
# ---------------------------------------------------------
print("🚀 Diffusion 본 학습을 시작합니다!")

for epoch in range(num_epochs):
    epoch_loss = 0
    
    for batch_idx, (x_0,) in enumerate(dataloader):
        x_0 = x_0.to(device)
        b_size = x_0.size(0)
        
        # 1. 무작위 타임스텝 t 추출 (배치 내 각 샘플마다 다르게)
        t = torch.randint(0, timesteps, (b_size,), device=device).long()
        
        # 2. 주입할 순수 가우시안 노이즈(epsilon) 생성
        noise = torch.randn_like(x_0)
        
        # 3. 특정 타임스텝 t에 해당하는 누적 알파 값 가져오기
        sqrt_alphas_cumprod_t = torch.sqrt(alphas_cumprod[t])[:, None, None]
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1. - alphas_cumprod[t])[:, None, None]
        
        # 4. 노이즈가 섞인 이미지(x_t) 생성 (수식 기반 한방 계산)
        x_t = sqrt_alphas_cumprod_t * x_0 + sqrt_one_minus_alphas_cumprod_t * noise
        
        # 5. UNet 모델에게 x_t를 주고 "원래 섞인 노이즈"를 예측하라고 지시
        predicted_noise = model(x_t, t)
        
        # 6. 실제 주입한 노이즈와 모델이 예측한 노이즈 비교 (Loss 계산)
        loss = criterion(predicted_noise, noise)
        
        # 7. 역전파 및 가중치 업데이트
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item()
        
    avg_loss = epoch_loss / len(dataloader)
    
    # 10 에포크마다 진행 상황 출력 및 모델 중간 저장
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"[Epoch {epoch+1:04d}/{num_epochs}] 📉 평균 Loss: {avg_loss:.6f}")
        torch.save(model.state_dict(), "ecg_diffusion_unet.pth")

print("🎉 훈련 완료! 모델 가중치가 'ecg_diffusion_unet.pth'로 저장되었습니다.")