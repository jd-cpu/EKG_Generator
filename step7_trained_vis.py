import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------
# 1. 생성자 모델 (앞선 단계와 동일 구조)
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

# ---------------------------------------------------------
# 2. 모델 로드 및 데이터 생성
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
latent_dim = 100

print("🧠 저장된 위조범의 뇌(가중치)를 불러오는 중...")
netG = ECGGenerator(latent_dim).to(device)
# 방금 훈련시킨 가중치 덮어씌우기 (weights_only=True로 보안 경고 방지)
netG.load_state_dict(torch.load("ecg_generator_weights.pth", weights_only=True))
netG.eval()

with torch.no_grad():
    noise = torch.randn(1, latent_dim, device=device)
    fake_ecg = netG(noise).cpu().numpy()[0] # [12, 1000]

# ---------------------------------------------------------
# 3. 훈련된 결과 시각화
# ---------------------------------------------------------
lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
time_axis = np.linspace(0, 10, 1000)

fig, axes = plt.subplots(12, 1, figsize=(10, 15), sharex=True)
fig.suptitle("Generated 12-Lead ECG (Trained on 50 Samples, 30 Epochs)", fontsize=16)

for i in range(12):
    axes[i].plot(time_axis, fake_ecg[i], color='blue', linewidth=1) # 훈련된 파형은 파란색으로
    axes[i].set_ylabel(lead_names[i], rotation=0, labelpad=20, fontsize=12, fontweight='bold')
    axes[i].grid(True, linestyle='--', alpha=0.6)
    axes[i].set_ylim(-1.5, 1.5)

axes[-1].set_xlabel("Time (seconds)", fontsize=12)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])

plt.savefig("trained_fake_ecg.png")
print("✅ 훈련된 모델 시각화 완료! 'trained_fake_ecg.png' 파일을 열어보세요.")