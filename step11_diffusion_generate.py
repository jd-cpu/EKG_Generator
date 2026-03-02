import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import math
from tqdm import tqdm

# ---------------------------------------------------------
# 1. 디바이스 세팅 (Apple M1 GPU 가속)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 디바이스 세팅 완료: {device}")

# ---------------------------------------------------------
# 2. 모델 아키텍처 로드 (Step 9/10과 동일한 UNet 구조)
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

# ---------------------------------------------------------
# 3. 모델 가중치 덮어씌우기
# ---------------------------------------------------------
model = ECGDiffusionUNet().to(device)
try:
    model.load_state_dict(torch.load("ecg_diffusion_unet.pth", weights_only=True))
    print("🧠 훈련된 모델의 가중치를 성공적으로 불러왔습니다.")
except FileNotFoundError:
    print("⚠️ 'ecg_diffusion_unet.pth' 파일이 없어 빈 뇌(초기화 상태)로 진행합니다.")
model.eval()

# ---------------------------------------------------------
# 4. Diffusion 노이즈 스케줄러 복구 (학습 때와 동일하게)
# ---------------------------------------------------------
timesteps = 1000
betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)
alphas_cumprod_prev = torch.cat([torch.tensor([1.0], device=device), alphas_cumprod[:-1]])
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

# ---------------------------------------------------------
# 5. 역방향 생성 루프 (Reverse Process / DDPM Sampling)
# ---------------------------------------------------------
print("🎨 순수 가우시안 노이즈에서 12유도 심전도를 조각하기 시작합니다...")

# 1) 완전한 무작위 노이즈에서 시작 [1, 12, 1000]
x_t = torch.randn(1, 12, 1000, device=device)

# 2) 999부터 0까지 거꾸로 스텝을 밟으며 노이즈를 제거
with torch.no_grad():
    for i in tqdm(reversed(range(timesteps)), total=timesteps, desc="노이즈 깎아내는 중"):
        t = torch.tensor([i], device=device).long()
        
        # 모델이 현재 상태에서 '섞여있을 것 같은 노이즈'를 예측
        predicted_noise = model(x_t, t)
        
        # 스케줄러 수식을 이용해 현재 파형에서 노이즈를 살짝 덜어냄 (수식 기반)
        alpha_t = alphas[t][:, None, None]
        alpha_cumprod_t = alphas_cumprod[t][:, None, None]
        beta_t = betas[t][:, None, None]
        
        # 평균 계산
        mean = (1 / torch.sqrt(alpha_t)) * (x_t - (beta_t / torch.sqrt(1 - alpha_cumprod_t)) * predicted_noise)
        
        # 마지막 스텝(t=0)이 아니면 아주 약간의 노이즈를 다시 더해줌 (Langevin Dynamics)
        if i > 0:
            noise = torch.randn_like(x_t)
            variance = torch.sqrt(posterior_variance[t])[:, None, None] * noise
            x_t = mean + variance
        else:
            x_t = mean

# 최종 결과물을 CPU 및 Numpy 배열로 변환
generated_ecg = x_t.cpu().numpy()[0]

# ---------------------------------------------------------
# 6. 최종 시각화
# ---------------------------------------------------------
lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
time_axis = np.linspace(0, 10, 1000)

fig, axes = plt.subplots(12, 1, figsize=(10, 15), sharex=True)
fig.suptitle("Generated 12-Lead ECG via Diffusion Model", fontsize=16)

for i in range(12):
    axes[i].plot(time_axis, generated_ecg[i], color='red', linewidth=1)
    axes[i].set_ylabel(lead_names[i], rotation=0, labelpad=20, fontsize=12, fontweight='bold')
    axes[i].grid(True, linestyle='--', alpha=0.6)
    
axes[-1].set_xlabel("Time (seconds)", fontsize=12)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])

plt.savefig("diffusion_final_ecg.png")
print("✅ 최종 생성 및 시각화 완료! 'diffusion_final_ecg.png' 파일을 확인하세요.")