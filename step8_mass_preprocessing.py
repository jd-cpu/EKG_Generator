import pandas as pd
import numpy as np
import wfdb
import os
from tqdm import tqdm

# ---------------------------------------------------------
# 1. 경로 설정 및 메타데이터 로드
# ---------------------------------------------------------
# 압축 푼 폴더 경로 지정
db_path = 'ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/'

print("📂 PTB-XL 메타데이터(CSV)를 읽는 중...")
# 환자 정보 및 파일 경로가 담긴 CSV 읽기
df = pd.read_csv(os.path.join(db_path, 'ptbxl_database.csv'), index_col='ecg_id')

# 100Hz 해상도 데이터 경로만 추출 (우리 모델 기준)
# filename_lr 컬럼에 'records100/00000/00001_lr' 같은 경로가 들어있음
file_paths = df['filename_lr'].tolist()

# ---------------------------------------------------------
# 2. 2.1만 개 데이터 일괄 로드 및 차원 매핑
# ---------------------------------------------------------
print(f"🚀 총 {len(file_paths)}개의 12유도 심전도 데이터 변환 시작...")

ecg_data_list = []
failed_count = 0

# tqdm으로 진행률 바 표시
for path in tqdm(file_paths, desc="데이터 정제 및 텐서 매핑"):
    full_record_path = os.path.join(db_path, path)
    
    try:
        # wfdb로 시그널 로드 (shape: 1000, 12)
        signals, meta = wfdb.rdsamp(full_record_path)
        
        # 텐서 매핑: [Length, Channels] -> [Channels, Length] (12, 1000)
        signals_t = np.transpose(signals)
        
        # NaN(결측치)가 있는지 확인하고, 있으면 0으로 채움
        if np.isnan(signals_t).any():
            signals_t = np.nan_to_num(signals_t)
            
        ecg_data_list.append(signals_t)
        
    except Exception as e:
        failed_count += 1

# ---------------------------------------------------------
# 3. 초고속 포맷(.npy)으로 저장 (Colab 업로드용)
# ---------------------------------------------------------
print("\n📦 수집된 데이터를 하나의 거대한 Numpy 배열로 압축 중...")
# [Batch, 12, 1000] 형태로 변환 (float32로 메모리 최적화)
final_tensor_array = np.array(ecg_data_list, dtype=np.float32)

print(f"📊 최종 데이터셋 Shape: {final_tensor_array.shape}")
print(f"❌ 로드 실패 건수: {failed_count}건")

# npy 파일로 저장
save_filename = "ptbxl_12lead_tensor.npy"
np.save(save_filename, final_tensor_array)

print(f"✅ 전처리 완벽 성공! '{save_filename}' 파일이 생성되었습니다.")
print("💡 이 파일을 나중에 구글 드라이브에 올리면 Colab에서 1초 만에 2만 개의 데이터를 메모리에 올릴 수 있습니다.")