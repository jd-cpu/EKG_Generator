import torch
import torch.nn as nn

# ---------------------------------------------------------
# 1. 하드웨어 디바이스 세팅 (Apple M1 GPU 가속)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ---------------------------------------------------------
# 2. 생성자 (Generator) 모델
# ---------------------------------------------------------
class ECGGenerator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        # 100차원 노이즈를 받아서 256채널 x 125길이 로 증폭 (125 * 2 * 2 * 2 = 1000)
        self.fc = nn.Linear(latent_dim, 256 * 125)
        
        # ConvTranspose1d를 통해 시계열 길이를 2배씩 늘려가며 1000으로 맞춤
        self.deconv = nn.Sequential(
            # [Batch, 256, 125] -> [Batch, 128, 250]
            nn.ConvTranspose1d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            
            # [Batch, 128, 250] -> [Batch, 64, 500]
            nn.ConvTranspose1d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(True),
            
            # [Batch, 64, 500] -> [Batch, 12, 1000] (최종 12유도 심전도)
            nn.ConvTranspose1d(64, 12, kernel_size=4, stride=2, padding=1),
            nn.Tanh() # 파형 데이터를 -1 ~ 1 사이로 정규화하여 출력
        )

    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 125) # [Batch, Channels, Length] 차원으로 변환
        x = self.deconv(x)
        return x

# ---------------------------------------------------------
# 3. 판별자 (Discriminator) 모델
# ---------------------------------------------------------
class ECGDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # 1000 -> 500 -> 250 -> 125 로 길이를 줄이면서 패턴 추출
        self.conv = nn.Sequential(
            # [Batch, 12, 1000] -> [Batch, 64, 500]
            nn.Conv1d(12, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # [Batch, 64, 500] -> [Batch, 128, 250]
            nn.Conv1d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # [Batch, 128, 250] -> [Batch, 256, 125]
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # 최종 판별: 가짜(0)인지 진짜(1)인지 0~1 사이의 확률로 출력
        self.fc = nn.Sequential(
            nn.Linear(256 * 125, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1) # 1D 텐서로 쫙 펴기 (Flatten)
        x = self.fc(x)
        return x

# ---------------------------------------------------------
# 4. 텐서 차원(Shape) 매핑 로직 테스트
# ---------------------------------------------------------
if __name__ == "__main__":
    batch_size = 16
    latent_dim = 100

    # 모델 생성 및 M1 GPU(mps)로 이동
    netG = ECGGenerator(latent_dim).to(device)
    netD = ECGDiscriminator().to(device)

    # 무작위 노이즈 생성 [Batch: 16, Latent_Dim: 100]
    noise = torch.randn(batch_size, latent_dim, device=device)
    
    # 1. 생성자에 노이즈 통과 -> 가짜 심전도 생성
    fake_ecg = netG(noise)
    print(f"✅ 생성자 출력 Shape: {fake_ecg.shape}") # 목표: [16, 12, 1000]

    # 2. 판별자에 가짜 심전도 통과 -> 진위 여부 판별
    validity = netD(fake_ecg)
    print(f"✅ 판별자 출력 Shape: {validity.shape}") # 목표: [16, 1]