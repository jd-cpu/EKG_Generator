import wfdb
import numpy as np
import torch

# ---------------------------------------------------------
# 1. PTB-XL 오픈소스 데이터 호출 (PhysioNet API 경로 버그 수정)
# ---------------------------------------------------------
print("🌐 PhysioNet 서버에서 실제 환자의 12유도 심전도(PTB-XL) 샘플을 당겨옵니다...")

# pn_dir에 폴더 경로까지 통째로 넣고, record에는 파일명만 넣어야 안전함
record_name = '00001_lr'
db_dir = 'ptb-xl/1.0.3/records100/00000'

try:
    # rdsamp: 시그널 데이터(파형)와 메타데이터(채널 정보 등)를 한 번에 로드
    signals, fields = wfdb.rdsamp(record_name, pn_dir=db_dir)
    
    # ---------------------------------------------------------
    # 2. 텐서 차원(Shape) 매핑: [Length, 12] -> [Batch, 12, Length]
    # ---------------------------------------------------------
    # 1) Transpose: (1000, 12) -> (12, 1000)으로 뒤집기
    signals_t = np.transpose(signals)
    
    # 2) PyTorch Tensor 변환 및 Batch 차원(맨 앞) 추가: -> (1, 12, 1000)
    real_ecg_tensor = torch.tensor(signals_t, dtype=torch.float32).unsqueeze(0)
    
    print(f"✅ 리얼 12유도 데이터 추출 및 텐서 변환 완료!")
    print(f"📊 최종 텐서 Shape: {real_ecg_tensor.shape}")
    print(f"📋 확보된 12개 채널: {fields['sig_name']}")

except Exception as e:
    print(f"❌ 데이터 호출 실패: {e}")