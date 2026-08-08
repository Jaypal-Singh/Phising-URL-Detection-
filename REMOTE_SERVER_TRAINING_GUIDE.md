# Remote Server Training Guide for Phishing URL Detection

This guide provides step-by-step instructions to connect to your university/company supercomputer facility, upload your project, configure it to run on the GPU, and execute training in the background.

---

## 1. Connection Details (SSH Connection)

You have two ways to connect depending on your physical location:

*   **In Campus (LAN):**
    *   **IP Address:** `192.168.49.245`
    *   **Port:** `22`
    *   **SSH Command:** 
        ```bash
        ssh jsit_spce@192.168.49.245
        ```
*   **Outside Campus / Remote (WAN):**
    *   **IP Address:** `202.131.110.56`
    *   **Port:** `2222`
    *   **SSH Command:**
        ```bash
        ssh -p 2222 jsit_spce@202.131.110.56
        ```

> [!WARNING]
> When logging in for the first time, use the password **`ZY5xPZWp`**. You should immediately change your password for security reasons by running:
> ```bash
> passwd
> ```

---

## 2. Step-by-Step Training Process

Follow these steps to set up and run your project on the server:

### Step 2.1: Transfer Your Local Project to the Server
You do not need to transfer virtual environments (`.venv`), artifacts, or logs. You only need the code files and datasets.
If using a GUI client (like **WinSCP** or **FileZilla**), connect to the remote host using the settings above and copy the folder.

If using the command line (run this from your local project directory `d:\Phising URL Detection` in a local PowerShell/Terminal):

```powershell
# If outside campus (using port 2222)
scp -P 2222 -r src data data_schema requirements.txt setup.py run_pipeline.py jsit_spce@202.131.110.56:~/phishing_url_detection/

# If inside campus (using port 22)
scp -r src data data_schema requirements.txt setup.py run_pipeline.py jsit_spce@192.168.49.245:~/phishing_url_detection/
```

---

### Step 2.2: Log in to the Server and Set Up Environment
SSH into the server, create a Python virtual environment, and install dependencies.

```bash
# 1. Connect to the server
ssh -p 2222 jsit_spce@202.131.110.56

# 2. Go to the project directory
cd ~/phishing_url_detection

# 3. Create a python virtual environment
python3 -m venv venv

# 4. Activate the virtual environment
source venv/bin/activate

# 5. Install PyTorch with GPU support (Supercomputer usually has NVIDIA GPUs)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 6. Install the rest of the project requirements
pip install -r requirements.txt

# 7. Install your project package in editable mode
pip install -e .
```

---

### Step 2.3: Optimize Training Settings for Supercomputer GPU
Since the supercomputer is equipped with GPU acceleration, you do not need to cap your dataset or freeze BERT. Let's make some adjustments to use the full capacity.

Modify the configuration in `src/entity/config_entity.py` on the server:
*   Set `self.max_training_samples = None` to train on the **entire dataset** instead of just `10000` samples.
*   Set `self.freeze_bert = False` to **fine-tune BERT layers** (this allows the transformer to learn phishing-specific URL subword contexts better, increasing accuracy).
*   Adjust `self.epochs` to `5` or `10` to get higher accuracy.

To edit files on the server directly via SSH, you can use:
```bash
nano src/entity/config_entity.py
```
*(Press `Ctrl+O` then `Enter` to save, and `Ctrl+X` to exit).*

---

### Step 2.4: Running Training in the Background (Crucial)
BERT fine-tuning takes time. If you run the training directly in your terminal and your internet disconnects, the training will crash. 
To prevent this, use `nohup` or `screen` so the execution continues in the background even if you close the terminal.

#### Option A: Using `nohup` (Simplest)
```bash
# Run in background and redirect output to train.log
nohup python run_pipeline.py > train.log 2>&1 &

# Find the background process ID (PID)
echo $!
```
*   **To check the live training progress/logs:**
    ```bash
    tail -f train.log
    ```

#### Option B: Using `screen` (Recommended)
```bash
# 1. Start a screen session named "train"
screen -S train

# 2. Activate virtual env
source venv/bin/activate

# 3. Run training
python run_pipeline.py

# 4. Detach from screen (leave it running) by pressing:
#    Ctrl + A, followed by D

# 5. Now you can safely close your terminal or log out!

# 6. To resume/check the training later:
screen -r train
```

---

### Step 2.5: Copying Trained Model Back to Local Machine
Once training completes, the model files will be saved in `models/model.pth` and `models/preprocessor.pkl`. 
You can download them back to your local computer.

Run this command **on your local machine** (not on the server):

```powershell
# Run on local command prompt / terminal:
# If outside campus:
scp -P 2222 jsit_spce@202.131.110.56:~/phishing_url_detection/models/model.pth "./models/model.pth"
scp -P 2222 jsit_spce@202.131.110.56:~/phishing_url_detection/models/preprocessor.pkl "./models/preprocessor.pkl"
```

---

## 3. How to Check If CUDA (GPU) is Available on the Server

To make sure your PyTorch setup is correctly communicating with the server's GPU:
Run this simple check:
```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```
If it prints `CUDA Available: True`, the model will automatically train on the GPU! (The codebase uses `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` in `src/components/model_trainer.py`).
