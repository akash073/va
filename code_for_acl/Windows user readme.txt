

1. Enable wsl
2. install ubuntu

wsl --list --online
wsl --install -d Ubuntu-24.04


3. install miniconda

mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm ~/miniconda3/miniconda.sh

~/miniconda3/bin/conda init bash
source ~/.bashrc

3. make sure nvidia-smi works

nvidia-smi --query-gpu=name,driver_version,power.draw,power.limit,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv



3. install conda enviroment

conda config --append channels conda-forge

conda create --name vlm -y python=3.12 

4. Install torch 

python -c "import torch; print('Available:', torch.cuda.is_available(), '| Version:', torch.version.cuda)"
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132

5. Finally install

python -m pip install transformers tqdm pandas python-dateutil pynvml nvidia-ml-py py-cpuinfo fvcore codecarbon  peft fvcore bitsandbytes accelerate datasets openpyxl ipykernel Pillow einops sentence-transformers


