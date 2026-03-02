# 🧬 12-Lead ECG Synthesis using 1D-Diffusion Models

이 프로젝트는 의료 시계열 데이터(12-Lead ECG) 생성 분야를 타겟팅하여, 실제 PTB-XL 오픈소스 데이터를 기반으로 1D-Diffusion UNet 아키텍처를 로컬(Apple M1)부터 클라우드(Google Colab)까지 구축한 파이프라인입니다.

## 🚀 Project Pipeline
1. **Data Preprocessing (`step8_mass_preprocessing.py`)**: 
   - 21,837개의 PTB-XL 환자 데이터를 `[Batch, 12, 1000]` 형태의 텐서로 매핑 및 고속 포맷(.npy) 변환.
2. **Architecture (`step9_diffusion_unet.py`)**: 
   - 12개 채널 간의 공간적/전기적 상관관계를 학습하기 위한 1D-Convolution 기반의 Diffusion UNet 설계 및 Sinusoidal Time Embedding 적용.
3. **Training (`step13_colab_master.py`)**: 
   - 대규모 GPU 연산을 위한 통합 훈련 스크립트. DDPM(Denoising Diffusion Probabilistic Models) 기반의 Forward/Reverse 프로세스 구현.
4. **Evaluation (`step12_evaluate.py`)**: 
   - 생성된 합성 심전도와 실제 심전도의 주파수 성분(PSD)을 FFT로 비교 분석하는 자동 채점기(MAE) 구축.

## 🛠 Tech Stack
- **Framework**: PyTorch
- **Hardware**: Apple Silicon (MPS) for local testing, NVIDIA A100 (Colab Pro) for main training
- **Libraries**: `wfdb`, `scipy`, `numpy`, `matplotlib`

## 💡 Key Learnings & Next Steps
- 단순한 GAN의 Mode Collapse 한계를 극복하기 위해 Diffusion 아키텍처 도입.
- 로컬과 클라우드의 자원을 이원화하여 전처리 및 본 학습의 병목 분리 완수.
- (향후 계획) 훈련이 완료된 가중치를 통한 양질의 희귀 심질환 합성 데이터 대량 확보.
