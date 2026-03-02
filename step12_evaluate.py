import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

# ---------------------------------------------------------
# 1. 평가용 데이터 로드 (진짜 vs 가짜)
# ---------------------------------------------------------
print("📊 자동 채점기 가동: 진짜 데이터와 가짜 데이터의 주파수를 비교합니다.")

# 1) 진짜 데이터 (이전에 만든 npy 파일에서 100개만 샘플링)
try:
    real_data = np.load("ptbxl_12lead_tensor.npy")[:100] 
    real_data = real_data / (np.max(np.abs(real_data)) + 1e-5) # 정규화
except FileNotFoundError:
    print("⚠️ 실제 데이터가 없어 임의의 사인파형(가짜 진짜)을 생성합니다.")
    time = np.linspace(0, 10, 1000)
    real_data = np.sin(time * 5) + np.random.randn(100, 12, 1000) * 0.1

# 2) 가짜 데이터 (모델이 훈련되지 않았으므로, 방금 전 11단계처럼 순수 노이즈를 가정)
# 나중에 진짜 학습이 끝나면, 11단계 코드로 생성한 데이터를 여기에 넣음
fake_data = np.random.randn(100, 12, 1000).astype(np.float32)

# ---------------------------------------------------------
# 2. 푸리에 변환 (주파수 스펙트럼 밀도 - PSD 계산)
# ---------------------------------------------------------
# 샘플링 주파수: 100Hz (1초에 100번 측정)
fs = 100 

def calculate_psd(data):
    """
    데이터의 주파수 성분(Power Spectral Density)을 계산하여 평균을 냄.
    data shape: [Batch, Channels, Length]
    """
    freqs, psd = welch(data, fs=fs, nperseg=256, axis=2)
    # 배치(Batch)와 채널(Channels)에 대해 평균을 내어 하나의 대표 주파수 선으로 만듦
    mean_psd = np.mean(psd, axis=(0, 1))
    return freqs, mean_psd

real_freqs, real_psd = calculate_psd(real_data)
fake_freqs, fake_psd = calculate_psd(fake_data)

# ---------------------------------------------------------
# 3. 수학적 오차(채점) 계산 및 시각화
# ---------------------------------------------------------
# 두 주파수 분포 간의 차이 (Mean Absolute Error) 계산
mae_score = np.mean(np.abs(real_psd - fake_psd))
print(f"📉 주파수 도메인 오차(MAE): {mae_score:.4f} (0에 가까울수록 완벽한 모델!)")

# 그래프 그리기
plt.figure(figsize=(10, 6))
plt.plot(real_freqs, real_psd, label='Real ECG', color='blue', linewidth=2)
plt.plot(fake_freqs, fake_psd, label='Fake ECG (Untrained)', color='red', linestyle='dashed', linewidth=2)

plt.title("Frequency Spectrum Comparison (Real vs Fake)", fontsize=16)
plt.xlabel("Frequency (Hz)", fontsize=12)
plt.ylabel("Power Spectral Density", fontsize=12)
plt.xlim(0, 50) # 심전도의 주요 성분은 0~50Hz 안에 다 있음
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

plt.savefig("step12_evaluation_result.png")
print("✅ 평가 완료! 'step12_evaluation_result.png' 파일을 확인하세요.")