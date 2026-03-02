import torch
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# ---------------------------------------------------------
# 1. 하드웨어 디바이스 세팅 (Apple M1 GPU 가속)
# ---------------------------------------------------------
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 현재 사용 중인 디바이스: {device}")

# ---------------------------------------------------------
# 2. 가짜(Dummy) 12유도 심전도 데이터 생성
# ---------------------------------------------------------
# 목표 형태: [Batch, 12(Channels), Sequence_Length]
num_samples = 100     # 가짜 환자 수 (데이터 100개)
num_channels = 12     # 12유도 심전도 (고정)
seq_length = 1000     # 시계열 길이 (예: 1000 timestamp)

print("🧪 가짜 12유도 시계열 데이터 생성 중...")

# 기본 노이즈 배열 생성
dummy_data = np.random.randn(num_samples, num_channels, seq_length) * 0.1

# 12개 채널 간의 전기적/공간적 차이를 흉내내기 위해 채널마다 다른 파동(Sine Wave) 추가
time_steps = np.linspace(0, 10, seq_length)
for i in range(num_channels):
    dummy_data[:, i, :] += np.sin(time_steps * (2.0 + i * 0.2)) 

# PyTorch 모델 입력용으로 데이터 타입 변환 (float32 필수)
dummy_data = dummy_data.astype(np.float32)
print(f"📊 생성된 전체 데이터 Shape: {dummy_data.shape}") # 예상: (100, 12, 1000)

# ---------------------------------------------------------
# 3. PyTorch DataLoader로 패킹 (전처리)
# ---------------------------------------------------------
# NumPy 배열을 PyTorch Tensor로 변환
tensor_x = torch.from_numpy(dummy_data)

# 생성 모델(GAN/Diffusion) 훈련용이므로 정답(Label)은 가짜로 0으로 채움
tensor_y = torch.zeros(num_samples)

# 데이터셋 묶기
dataset = TensorDataset(tensor_x, tensor_y)

# 데이터로더 생성 (M1 16GB RAM 고려, Batch Size는 16으로 설정)
batch_size = 16
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

# ---------------------------------------------------------
# 4. 검증 (단일 배치 추출)
# ---------------------------------------------------------
for batch_x, batch_y in dataloader:
    print(f"✅ 모델에 들어갈 첫 번째 배치의 Shape: {batch_x.shape}") 
    # 반드시 [16, 12, 1000] 형태로 나와야 성공
    break