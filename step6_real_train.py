import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import wfdb
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------
# 1. 디바이스 세팅 (M1 GPU)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
batch_size = 16
latent_dim = 100
num_epochs = 30 # 미니 테스트용이므로 30번만 반복

# ---------------------------------------------------------
# 2. 실제 PTB-XL 데이터 다운로드 및 수집 (50개)
# ---------------------------------------------------------
print("🌐 PhysioNet에서 실제 환자 심전도 50개 수집 시작... (약 10~20초 소요)")
db_dir = 'ptb-xl/1.0.3/records100/00000'
real_ecg_list = []

for i in range(1, 51):
    record_name = f"{i:05d}_lr" # 00001_lr ~ 00050_lr
    try:
        signals, _ = wfdb.rdsamp(record_name, pn_dir=db_dir)
        signals_t = np.transpose(signals) # (1000, 12) -> (12, 1000)
        real_ecg_list.append(signals_t)
    except:
        pass # 파일이 없거나 에러 나면 무시하고 다음으로 넘어감

# 리스트를 하나의 커다란 PyTorch Tensor로 변환
real_data_numpy = np.array(real_ecg_list, dtype=np.float32)
real_data_tensor = torch.tensor(real_data_numpy)

print(f"✅ 수집 완료! 확보된 진짜 데이터 Shape: {real_data_tensor.shape}")

# 데이터로더 생성
dataset = TensorDataset(real_data_tensor, torch.zeros(len(real_data_tensor)))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# ---------------------------------------------------------
# 3. 모델 정의 (Step 2, 3과 동일 - 핵심 뼈대)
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
        return self.fc(self.conv(x).view(x.size(0), -1))

netG = ECGGenerator(latent_dim).to(device)
netD = ECGDiscriminator().to(device)
criterion = nn.BCELoss()
optimizerD = optim.Adam(netD.parameters(), lr=0.0002, betas=(0.5, 0.999))
optimizerG = optim.Adam(netG.parameters(), lr=0.0002, betas=(0.5, 0.999))

# ---------------------------------------------------------
# 4. 실전 학습 루프
# ---------------------------------------------------------
print("🔥 진짜 데이터를 먹여가며 GAN 학습 시작! (M1 가속기 가동)")

for epoch in range(num_epochs):
    for i, (real_ecg, _) in enumerate(dataloader):
        real_ecg = real_ecg.to(device)
        b_size = real_ecg.size(0)

        label_real = torch.ones((b_size, 1), device=device)
        label_fake = torch.zeros((b_size, 1), device=device)

        # 1. 경찰(Discriminator) 훈련
        netD.zero_grad()
        lossD_real = criterion(netD(real_ecg), label_real)
        
        noise = torch.randn(b_size, latent_dim, device=device)
        fake_ecg = netG(noise)
        lossD_fake = criterion(netD(fake_ecg.detach()), label_fake)
        
        lossD = lossD_real + lossD_fake
        lossD.backward()
        optimizerD.step()

        # 2. 위조범(Generator) 훈련
        netG.zero_grad()
        lossG = criterion(netD(fake_ecg), label_real)
        lossG.backward()
        optimizerG.step()

    if (epoch + 1) % 10 == 0:
        print(f"[Epoch {epoch+1}/{num_epochs}] 👮경찰 Loss: {lossD.item():.4f} | 🦹위조범 Loss: {lossG.item():.4f}")

# ---------------------------------------------------------
# 5. 학습된 모델 저장 (중요!)
# ---------------------------------------------------------
torch.save(netG.state_dict(), "ecg_generator_weights.pth")
print("🎉 실전 훈련 완료! 학습된 위조범의 뇌(가중치)를 'ecg_generator_weights.pth'로 저장했습니다.")