export PATH=/usr/local/PPU_SDK/ppu-smi/bin:/usr/local/PPU_SDK/CUDA_SDK/bin:/usr/local/PPU_SDK/bin:/usr/local/bin:$PATH
export PPU_HOME=/usr/local/PPU_SDK CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export LD_LIBRARY_PATH=/usr/local/PPU_SDK/lib:/usr/local/lib:/usr/local/pccl/nccl_wrapper/lib:/usr/local/pccl/lib:/usr/local/PPU_SDK/CUDA_SDK/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export PPU_SDK=$PPU_HOME PPU_PATH=$PPU_HOME CUDA_PATH=$CUDA_HOME CUDA_SDK=$CUDA_HOME PCCL_PATH=/usr/local/pccl NCCL_PATH=/usr/local/pccl/nccl_wrapper
