import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------
# 1. 디바이스 및 하이퍼파라미터 세팅
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
batch_size = 16
latent_dim = 100
num_epochs = 50 # 훈련 반복 횟수

# ---------------------------------------------------------
# 2. 데이터 준비 (Step 1 축약)
# ---------------------------------------------------------
num_samples = 160 # 배치 사이즈에 딱 맞게 조정
dummy_data = np.random.randn(num_samples, 12, 1000) * 0.1
time_steps = np.linspace(0, 10, 1000)
for i in range(12):
    dummy_data[:, i, :] += np.sin(time_steps * (2.0 + i * 0.2))
dummy_data = dummy_data.astype(np.float32)

dataset = TensorDataset(torch.from_numpy(dummy_data), torch.zeros(num_samples))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# ---------------------------------------------------------
# 3. 모델 정의 (Step 2 축약)
# ---------------------------------------------------------
class ECGGenerator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 256 * 125)
        self.deconv = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 4, 2, 1), nn.BatchNorm1d(128), nn.ReLU(True),
            nn.ConvTranspose1d(128, 64, 4, 2, 1), nn.BatchNorm1d(64), nn.ReLU(True),
            nn.ConvTranspose1d(64, 12, 4, 2, 1), nn.Tanh()
        )
    def forward(self, z):
        x = self.fc(z).view(-1, 256, 125)
        return self.deconv(x)

class ECGDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(12, 64, 4, 2, 1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(64, 128, 4, 2, 1), nn.BatchNorm1d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(128, 256, 4, 2, 1), nn.BatchNorm1d(256), nn.LeakyReLU(0.2, inplace=True),
        )
        self.fc = nn.Sequential(nn.Linear(256 * 125, 1), nn.Sigmoid())
    def forward(self, x):
        x = self.conv(x)
        return self.fc(x.view(x.size(0), -1))

# ---------------------------------------------------------
# 4. 훈련 준비 (경찰과 위조범의 세팅)
# ---------------------------------------------------------
netG = ECGGenerator(latent_dim).to(device)
netD = ECGDiscriminator().to(device)

# 손실 함수: 이진 교차 엔트로피 (진짜=1, 가짜=0을 판별할 때 씀)
criterion = nn.BCELoss()

# 옵티마이저(학습 방향을 잡아주는 내비게이션, Adam 사용)
optimizerD = optim.Adam(netD.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=0.0002, betas=(0.5, 0.999))

# ---------------------------------------------------------
# 5. 본격적인 학습 루프 (Training Loop)
# ---------------------------------------------------------
print("🔥 12유도 심전도 GAN 학습 시작! (M1 가속기 윙윙 도는 중...)")

for epoch in range(num_epochs):
    for i, (real_ecg, _) in enumerate(dataloader):
        real_ecg = real_ecg.to(device)
        b_size = real_ecg.size(0)

        # 정답 라벨 (진짜는 1, 가짜는 0)
        label_real = torch.ones((b_size, 1), device=device)
        label_fake = torch.zeros((b_size, 1), device=device)

        # =========================================
        # (1) 판별자(Discriminator) 훈련: 경찰의 눈썰미 키우기
        # =========================================
        netD.zero_grad() # 경찰 머릿속 초기화
        
        # 진짜 심전도를 보고 '1(진짜)'라고 맞추도록 학습
        output_real = netD(real_ecg)
        lossD_real = criterion(output_real, label_real)
        
        # 가짜 심전도 생성
        noise = torch.randn(b_size, latent_dim, device=device)
        fake_ecg = netG(noise)
        
        # 가짜 심전도를 보고 '0(가짜)'라고 맞추도록 학습
        # (detach()를 써서 위조범 모델이 같이 학습되는 걸 방지)
        output_fake = netD(fake_ecg.detach()) 
        lossD_fake = criterion(output_fake, label_fake)
        
        # 경찰의 총 손실 = 진짜 틀린 값 + 가짜 틀린 값
        lossD = lossD_real + lossD_fake
        lossD.backward() # 오차 역전파 (어디서 틀렸는지 계산)
        optimizerD.step() # 경찰 실력 업데이트

        # =========================================
        # (2) 생성자(Generator) 훈련: 위조범의 퀄리티 높이기
        # =========================================
        netG.zero_grad() # 위조범 머릿속 초기화
        
        # 경찰이 방금 만든 가짜 심전도를 '1(진짜)'로 착각하도록 학습
        output_fake_for_G = netD(fake_ecg)
        lossG = criterion(output_fake_for_G, label_real)
        
        lossG.backward() # 오차 역전파
        optimizerG.step() # 위조범 실력 업데이트

    # 10 에포크마다 상황 보고
    if (epoch + 1) % 10 == 0:
        print(f"[Epoch {epoch+1}/{num_epochs}] 👮경찰(D) Loss: {lossD.item():.4f} | 🦹위조범(G) Loss: {lossG.item():.4f}")

print("🎉 가짜 데이터 훈련 루프 통과 완료! 코드가 정상 작동합니다.")