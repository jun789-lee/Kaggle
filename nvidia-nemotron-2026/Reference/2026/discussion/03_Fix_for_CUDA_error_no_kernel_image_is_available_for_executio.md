# Fix for “CUDA error: no kernel image is available for execution on the device” on RTX PRO 6000 Blackwell 

- **작성자**: Adarsh Kumar
- **작성일**: 2026-03-17
- **추천수**: 18
- **원본 URL**: https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge/discussion/681820

---

This competition provides an **NVIDIA RTX PRO 6000 Blackwell** GPU. When trying to fine-tune the Nemotron model with LoRA, you may encounter the following error during training:

```
AcceleratorError: CUDA error: no kernel image is available for execution on the device
```

I initially thought something was wrong in my training pipeline and spent **2–3 hours debugging** tokenization, Trainer setup, LoRA configuration, etc. However, the issue is actually much simpler.

**Reason:**
The default PyTorch build in the environment supports CUDA architectures up to **sm_90**, but the RTX PRO 6000 (Blackwell) uses **sm_120**. Because of this mismatch, CUDA kernels cannot run and training fails.

**Solution:**
Install a PyTorch build compiled with CUDA 12.8+ (nightly) that includes support for the Blackwell architecture.

Run this before importing `torch` or `transformers`:

```bash
!pip uninstall -y torch torchvision torchaudio
!pip install --no-cache-dir torch torchvision torchaudio --index-url
https://download.pytorch.org/whl/nightly/cu128
!pip install mamba-ssm --no-build-isolation
```

After installing, **restart the kernel from the Run menu**, and the training should start normally.

Hope this saves others some debugging time 🙂
