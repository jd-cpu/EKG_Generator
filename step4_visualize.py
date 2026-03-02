import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------
# 1. 생성자 모델 (Step 2와 동일한 구조)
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
# 2. 가짜 심전도 데이터 1개 생성 (Inference)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
latent_dim = 100

# 모델 인스턴스화 (원래는 학습된 가중치를 불러와야 하지만, 우선 빈 모델로 테스트)
netG = ECGGenerator(latent_dim).to(device)
netG.eval() # 평가 모드 전환 (BatchNorm 등 비활성화)

# 1개의 노이즈 생성 -> 가짜 심전도 추출
with torch.no_grad():
    noise = torch.randn(1, latent_dim, device=device)
    fake_ecg = netG(noise).cpu().numpy() # [1, 12, 1000]

# 배치 차원 제거: [12, 1000]
ecg_sample = fake_ecg[0]

# ---------------------------------------------------------
# 3. 12-Lead ECG 시각화 (Matplotlib)
# ---------------------------------------------------------
lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
time_axis = np.linspace(0, 10, 1000) # 10초 기준

fig, axes = plt.subplots(12, 1, figsize=(10, 15), sharex=True)
fig.suptitle("Generated Fake 12-Lead ECG (Untrained)", fontsize=16)

for i in range(12):
    axes[i].plot(time_axis, ecg_sample[i], color='black', linewidth=1)
    axes[i].set_ylabel(lead_names[i], rotation=0, labelpad=20, fontsize=12, fontweight='bold')
    axes[i].grid(True, linestyle='--', alpha=0.6)
    
    # y축 범위 고정 (표준화된 파형 관찰용)
    axes[i].set_ylim(-1.5, 1.5)

axes[-1].set_xlabel("Time (seconds)", fontsize=12)
plt.tight_layout(rect=[0, 0.03, 1, 0.97])

# 이미지 파일로 저장 및 화면 출력
plt.savefig("fake_ecg_sample.png")
print("✅ 시각화 완료! 'fake_ecg_sample.png' 파일이 생성되었습니다.")
plt.show()