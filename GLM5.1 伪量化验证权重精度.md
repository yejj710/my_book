/usr/local/python3.11.14/lib/python3.11/site-packages/torch_npu/contrib/transfer_to_npu.py:347: ImportWarning: 
    *************************************************************************************************************
    The torch.Tensor.cuda and torch.nn.Module.cuda are replaced with torch.Tensor.npu and torch.nn.Module.npu now..
    The torch.cuda.DoubleTensor is replaced with torch.npu.FloatTensor cause the double type is not supported now..
    The backend in torch.distributed.init_process_group set to hccl now..
    The torch.cuda.* and torch.cuda.amp.* are replaced with torch.npu.* and torch.npu.amp.* now..
    The device parameters have been replaced with npu in the function below:
    torch.logspace, torch.randint, torch.hann_window, torch.rand, torch.full_like, torch.ones_like, torch.rand_like, torch.randperm, torch.arange, torch.frombuffer, torch.normal, torch._empty_per_channel_affine_quantized, torch.empty_strided, torch.empty_like, torch.scalar_tensor, torch.tril_indices, torch.bartlett_window, torch.ones, torch.sparse_coo_tensor, torch.randn, torch.kaiser_window, torch.tensor, torch.triu_indices, torch.as_tensor, torch.zeros, torch.randint_like, torch.full, torch.eye, torch._sparse_csr_tensor_unsafe, torch.empty, torch._sparse_coo_tensor_unsafe, torch.blackman_window, torch.zeros_like, torch.range, torch.sparse_csr_tensor, torch.randn_like, torch.from_file, torch._cudnn_init_dropout_state, torch._empty_affine_quantized, torch.linspace, torch.hamming_window, torch.empty_quantized, torch._pin_memory, torch.load, torch.set_default_device, torch.get_device_module, torch.sparse_compressed_tensor, torch.Tensor.new_empty, torch.Tensor.new_empty_strided, torch.Tensor.new_full, torch.Tensor.new_ones, torch.Tensor.new_tensor, torch.Tensor.new_zeros, torch.Tensor.to, torch.Tensor.pin_memory, torch.nn.Module.to, torch.nn.Module.to_empty
    *************************************************************************************************************
    
  warnings.warn(msg, ImportWarning)
/usr/local/python3.11.14/lib/python3.11/site-packages/torch_npu/contrib/transfer_to_npu.py:276: RuntimeWarning: torch.jit.script and torch.jit.script_method will be disabled by transfer_to_npu, which currently does not support them, if you need to enable them, please do not use transfer_to_npu.
  warnings.warn(msg, RuntimeWarning)
<frozen importlib._bootstrap>:241: DeprecationWarning: builtin type SwigPyPacked has no __module__ attribute
<frozen importlib._bootstrap>:241: DeprecationWarning: builtin type SwigPyObject has no __module__ attribute
2026-05-30 06:34:52,378 - msmodelslim.app.naive_quantization - WARNING - The file path '/home/weights' may be insecure because it can be written by others.
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - write directory exists, write file to directory './'
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - WARNING - The file '/home/yejiajun/test/fake_quant/w4a8.yaml' doesn't belong to the current user or group. current user is root, continue
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - quantization with following parameters:
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - model_type: GLM-5
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - model_path: /home/weights/GLM-5.1-w4a8
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - save_path: /home/yejiajun/test/fake_quant
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - device_type: DeviceType.CPU
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - using single device (default): cpu
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - config_path: /home/yejiajun/test/fake_quant/w4a8.yaml
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - trust_remote_code: True
2026-05-30 06:34:52,379 - msmodelslim.app.naive_quantization - INFO - ===========ANALYSE MODEL===========
2026-05-30 06:34:52,388 - msmodelslim.app.naive_quantization - INFO - Found 61 model adapters: ['DeepSeek-R1', 'DeepSeek-R1-0528', 'DeepSeek-R1-Distill-Qwen-1.5B', 'DeepSeek-R1-Distill-Qwen-7B', 'DeepSeek-V3', 'DeepSeek-V3-0324', 'DeepSeek-V3.1', 'DeepSeek-V3.2', 'DeepSeek-V3.2-Exp', 'FLUX.1-dev', 'GLM-4.5', 'GLM-4.6', 'GLM-4.6V', 'GLM-4.7', 'GLM-5', 'HunyuanVideo', 'Kimi-K2-Instruct-0905', 'Kimi-K2-Thinking', 'QwQ-32B', 'Qwen-QwQ-32B', 'Qwen1.5-110B', 'Qwen2-72B', 'Qwen2-7B', 'Qwen2-7B-Instruct', 'Qwen2.5-32B-Instruct', 'Qwen2.5-72B-Instruct', 'Qwen2.5-7B-Instruct', 'Qwen2.5-Coder-7B-Instruct', 'Qwen2.5-Omni-7B', 'Qwen2.5-VL-32B-Instruct', 'Qwen2.5-VL-72B-Instruct', 'Qwen2.5-VL-7B-Instruct', 'Qwen3-14B', 'Qwen3-235B', 'Qwen3-30B', 'Qwen3-32B', 'Qwen3-8B', 'Qwen3-Coder-480B-A35B', 'Qwen3-Next-80B-A3B-Instruct', 'Qwen3-Omni-30B-A3B-Instruct', 'Qwen3-Omni-30B-A3B-Thinking', 'Qwen3-VL-235B-A22B', 'Qwen3-VL-30B-A3B', 'Qwen3-VL-32B-Instruct', 'Qwen3-VL-4B-Instruct', 'Qwen3.5-122B-A10B', 'Qwen3.5-27B', 'Qwen3.5-35B-A3B', 'Qwen3.5-397B-A17B', 'Step-3.5-Flash', 'Wan2.1', 'Wan2.2', 'Wan2.2-I2V-A14B', 'Wan2.2-T2V-A14B', 'Wan2.2-TI2V-5B', 'Wan2_1', 'Wan2_2', 'default', 'hunyuan-video', 'hunyuan_video', 'hunyuanvideo']
2026-05-30 06:34:52,444 - msmodelslim.app.naive_quantization - WARNING - The file path '/home/weights' may be insecure because it can be written by others.
You are using a model of type glm_moe_dsa to instantiate a model of type . This is not supported for all configurations of models and can yield errors.
2026-05-30 06:34:54,222 - msmodelslim.app.naive_quantization - INFO - Using model adapter GLM5ModelAdapter.
2026-05-30 06:34:54,222 - msmodelslim.app.naive_quantization - INFO - ===========GET BEST PRACTICE===========
2026-05-30 06:34:54,223 - msmodelslim.app.naive_quantization - WARNING - The file '/home/yejiajun/test/fake_quant/w4a8.yaml' doesn't belong to the current user or group. current user is root, continue
2026-05-30 06:34:54,229 - msmodelslim.app.naive_quantization - INFO - Naive Quant apply config_path: /home/yejiajun/test/fake_quant/w4a8.yaml
2026-05-30 06:34:54,230 - msmodelslim.app.naive_quantization - WARNING - '/home/yejiajun/test/fake_quant/GLM-5_best_practice.yaml' already exist. The original file will be overwritten.
2026-05-30 06:34:54,233 - msmodelslim.app.naive_quantization - INFO - Get best practice glm_5_w4a8 success, config: /home/yejiajun/test/fake_quant/w4a8.yaml
2026-05-30 06:34:54,233 - msmodelslim.app.naive_quantization - INFO - ===========QUANTIZE MODEL===========
2026-05-30 06:34:54,278 - msmodelslim.core.quant_service.modelslim_v1 - INFO - Cleared safetensors under save_path: /home/yejiajun/test/fake_quant
2026-05-30 06:34:54,280 - msmodelslim.core.quant_service.modelslim_v1 - INFO - ==========QUANTIZATION: Prepare Persistence==========
2026-05-30 06:34:54,280 - msmodelslim.core.quant_service.modelslim_v1 - INFO - prepare Persistence to /home/yejiajun/test/fake_quant success
2026-05-30 06:34:54,280 - msmodelslim.core.quant_service.modelslim_v1 - INFO - Runner type not detected, using layer-wise pipeline.
2026-05-30 06:34:54,280 - msmodelslim.core.quant_service.modelslim_v1 - INFO - ==========QUANTIZATION: Run Quantization==========
2026-05-30 06:34:54,281 - msmodelslim.core.quant_service.modelslim_v1 - INFO - prepare dataset from test.json success
2026-05-30 06:34:54,281 - msmodelslim.core.quant_service.modelslim_v1 - INFO - Create runner RunnerType.LAYER_WISE success
2026-05-30 06:34:54,281 - msmodelslim.core.runner.layer_wise_runner - INFO - Start to handle dataset
2026-05-30 06:34:54,335 - msmodelslim.core.runner.layer_wise_runner - INFO - Handle dataset success
2026-05-30 06:34:54,335 - msmodelslim.core.runner.layer_wise_runner - INFO - Start to init model
2026-05-30 06:34:54,335 - msmodelslim.model.glm_5 - INFO - Model with 79 layers totally
2026-05-30 08:01:22,514 - msmodelslim.model.glm_5 - INFO - Replace 58224 GLM-5 Linear modules with fake quant IR before loading weights

Loading :   0%|          | 0/86 [00:00<?, ?it/s]



