import torch
import torch.nn as nn
import math

# ---------------------------------------------------------
# 1. 디바이스 세팅 (Apple M1 GPU 가속)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ---------------------------------------------------------
# 2. 시간에 따른 노이즈 정보 임베딩 (Sinusoidal Time Embedding)
# Diffusion 모델의 핵심: "지금 깎고 있는 파형이 몇 번째 노이즈 단계인가?"를 모델에 알려줌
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
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

# ---------------------------------------------------------
# 3. 1D 컨볼루션 블록 (시간 임베딩 융합)
# ---------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.mlp = nn.Linear(time_emb_dim, out_ch)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU()

    def forward(self, x, t):
        # 시간 정보를 채널 차원에 맞춰 더해줌
        time_emb = self.mlp(t)[(..., ) + (None, )] # [Batch, Out_Ch, 1]
        h = self.conv(x)
        h = h + time_emb 
        return self.relu(self.bn(h))

# ---------------------------------------------------------
# 4. 12-Lead ECG 전용 1D UNet 아키텍처
# 노이즈를 12채널 파형으로 깎아내는 장인(Model)
# ---------------------------------------------------------
class ECGDiffusionUNet(nn.Module):
    def __init__(self, channels=12, time_emb_dim=64):
        super().__init__()
        # 시간 임베딩 레이어
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # Encoder (Downsampling): 파형의 큰 맥락을 추출
        self.down1 = ConvBlock(channels, 64, time_emb_dim)  # [B, 64, 1000]
        self.pool1 = nn.MaxPool1d(2)                        # [B, 64, 500]
        self.down2 = ConvBlock(64, 128, time_emb_dim)       # [B, 128, 500]
        
        # Bottleneck: 가장 깊은 곳에서의 특성 압축
        self.bot = ConvBlock(128, 128, time_emb_dim)        # [B, 128, 500]
        
        # Decoder (Upsampling): 다시 1000길이의 정교한 파형으로 복원
        self.up1 = nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1) # [B, 64, 1000]
        self.up_block1 = ConvBlock(64 + 64, 64, time_emb_dim) # Skip connection 결합 [B, 64, 1000]
        
        # 최종 12채널 출력
        self.out = nn.Conv1d(64, channels, kernel_size=1)   # [B, 12, 1000]

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        
        # U-Net Down
        d1 = self.down1(x, t)
        d2 = self.down2(self.pool1(d1), t)
        
        # U-Net Bottleneck
        bot = self.bot(d2, t)
        
        # U-Net Up with Skip Connection (d1을 끌어와서 디테일 살림)
        u1 = self.up1(bot)
        u1_cat = torch.cat([u1, d1], dim=1) 
        out = self.up_block1(u1_cat, t)
        
        return self.out(out)

# ---------------------------------------------------------
# 5. 아키텍처 텐서 차원(Shape) 매핑 검증
# ---------------------------------------------------------
if __name__ == "__main__":
    print("🔬 1D-Diffusion UNet 아키텍처 차원 매핑 테스트 중...")
    batch_size = 16
    channels = 12
    seq_length = 1000
    
    # 1. 모델 생성
    model = ECGDiffusionUNet().to(device)
    
    # 2. 가상의 노이즈 낀 심전도 데이터 [16, 12, 1000]
    noisy_ecg = torch.randn(batch_size, channels, seq_length, device=device)
    
    # 3. 무작위 타임스텝 (예: 16개 배치 각각이 노이즈 제거 과정 중 어느 단계인지)
    t = torch.randint(0, 1000, (batch_size,), device=device)
    
    # 4. 모델 통과 (노이즈 예측)
    predicted_noise = model(noisy_ecg, t)
    
    print(f"✅ 입력 텐서 Shape: {noisy_ecg.shape}")
    print(f"✅ 출력 텐서 Shape: {predicted_noise.shape}")
    
    if noisy_ecg.shape == predicted_noise.shape:
        print("🎉 완벽합니다! U-Net의 입력과 출력 차원이 정확히 일치합니다. 실전 투입 준비 완료.")