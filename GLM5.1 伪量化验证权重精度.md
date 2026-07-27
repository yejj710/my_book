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

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00098-of-00099.safetensors:   0%|          | 0/2 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00098-of-00099.safetensors: 100%|██████████| 2/2 [00:00<00:00, 1016.43it/s]




Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00010-of-00099.safetensors:   0%|          | 0/5 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00010-of-00099.safetensors: 100%|██████████| 5/5 [00:00<00:00, 3050.40it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00011-of-00099.safetensors:   0%|          | 0/5 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00011-of-00099.safetensors: 100%|██████████| 5/5 [00:00<00:00, 3040.23it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00012-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00012-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1959.77it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00013-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00013-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2149.60it/s]

Loading :  15%|█▌        | 13/86 [00:00<00:00, 129.73it/s]

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00014-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00014-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1993.02it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00015-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00015-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1803.92it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00017-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00017-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 3056.63it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00018-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00018-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2068.10it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00019-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00019-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2464.63it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00020-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00020-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2193.33it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00021-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00021-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1998.91it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00023-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00023-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1924.35it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00024-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00024-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2287.97it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00025-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00025-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2598.06it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00026-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00026-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2162.12it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00027-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00027-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2152.47it/s]





Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00040-of-00099.safetensors:   0%|          | 0/8 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00040-of-00099.safetensors: 100%|██████████| 8/8 [00:00<00:00, 2294.01it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00041-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00041-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 2066.87it/s]


Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00042-of-00099.safetensors:   0%|          | 0/10 [00:00<?, ?it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00042-of-00099.safetensors: 100%|██████████| 10/10 [00:00<00:00, 1937.68it/s]



Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00008-of-00099.safetensors:  77%|███████▋  | 492/637 [00:44<00:14, 10.26it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00008-of-00099.safetensors:  78%|███████▊  | 494/637 [00:45<00:13, 10.30it/s][A




Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  48%|████▊     | 317/661 [00:37<00:44,  7.73it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  48%|████▊     | 318/661 [00:37<00:44,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  48%|████▊     | 319/661 [00:37<00:45,  7.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  48%|████▊     | 320/661 [00:38<00:44,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▊     | 321/661 [00:38<00:44,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▊     | 322/661 [00:38<00:45,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▉     | 323/661 [00:38<00:45,  7.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▉     | 324/661 [00:38<00:45,  7.38it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▉     | 325/661 [00:38<00:45,  7.35it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▉     | 326/661 [00:38<00:45,  7.30it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  49%|████▉     | 327/661 [00:39<00:46,  7.20it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|████▉     | 328/661 [00:39<00:46,  7.18it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|████▉     | 329/661 [00:39<00:46,  7.20it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|████▉     | 330/661 [00:39<00:45,  7.22it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|█████     | 331/661 [00:39<00:45,  7.19it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|█████     | 332/661 [00:39<00:45,  7.26it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  50%|█████     | 333/661 [00:39<00:44,  7.33it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████     | 334/661 [00:40<00:44,  7.31it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████     | 335/661 [00:40<00:44,  7.35it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████     | 336/661 [00:40<00:43,  7.42it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████     | 337/661 [00:40<00:43,  7.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████     | 338/661 [00:40<00:43,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████▏    | 339/661 [00:40<00:44,  7.29it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  51%|█████▏    | 340/661 [00:40<00:44,  7.24it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 341/661 [00:40<00:43,  7.30it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 342/661 [00:41<00:43,  7.36it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 343/661 [00:41<00:43,  7.35it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 344/661 [00:41<00:42,  7.42it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 345/661 [00:41<00:42,  7.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 346/661 [00:41<00:42,  7.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  52%|█████▏    | 347/661 [00:41<00:41,  7.53it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 348/661 [00:41<00:41,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 349/661 [00:42<00:41,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 350/661 [00:42<00:41,  7.50it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 351/661 [00:42<00:41,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 352/661 [00:42<00:41,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  53%|█████▎    | 353/661 [00:42<00:41,  7.42it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▎    | 354/661 [00:42<00:41,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▎    | 355/661 [00:42<00:41,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▍    | 356/661 [00:43<00:41,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▍    | 357/661 [00:43<00:40,  7.46it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▍    | 358/661 [00:43<00:40,  7.42it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▍    | 359/661 [00:43<00:40,  7.45it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  54%|█████▍    | 360/661 [00:43<00:40,  7.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▍    | 361/661 [00:43<00:40,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▍    | 362/661 [00:43<00:40,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▍    | 363/661 [00:43<00:39,  7.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▌    | 364/661 [00:44<00:39,  7.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▌    | 365/661 [00:44<00:38,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  55%|█████▌    | 366/661 [00:44<00:38,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▌    | 367/661 [00:44<00:38,  7.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▌    | 368/661 [00:44<00:37,  7.74it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▌    | 369/661 [00:44<00:37,  7.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▌    | 370/661 [00:44<00:38,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▌    | 371/661 [00:44<00:37,  7.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▋    | 372/661 [00:45<00:37,  7.73it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  56%|█████▋    | 373/661 [00:45<00:37,  7.75it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 374/661 [00:45<00:37,  7.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 375/661 [00:45<00:37,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 376/661 [00:45<00:37,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 377/661 [00:45<00:37,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 378/661 [00:45<00:37,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 379/661 [00:46<00:39,  7.14it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  57%|█████▋    | 380/661 [00:46<00:41,  6.85it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 381/661 [00:46<00:39,  7.06it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 382/661 [00:46<00:38,  7.21it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 383/661 [00:46<00:38,  7.28it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 384/661 [00:46<00:37,  7.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 385/661 [00:46<00:37,  7.37it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  58%|█████▊    | 386/661 [00:47<00:37,  7.37it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▊    | 387/661 [00:47<00:37,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▊    | 388/661 [00:47<00:37,  7.36it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▉    | 389/661 [00:47<00:36,  7.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▉    | 390/661 [00:47<00:36,  7.38it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▉    | 391/661 [00:47<00:36,  7.38it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▉    | 392/661 [00:47<00:36,  7.41it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  59%|█████▉    | 393/661 [00:47<00:36,  7.42it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|█████▉    | 394/661 [00:48<00:36,  7.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|█████▉    | 395/661 [00:48<00:35,  7.41it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|█████▉    | 396/661 [00:48<00:35,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|██████    | 397/661 [00:48<00:35,  7.37it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|██████    | 398/661 [00:48<00:35,  7.41it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  60%|██████    | 399/661 [00:48<00:34,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████    | 400/661 [00:48<00:34,  7.53it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████    | 401/661 [00:49<00:34,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████    | 402/661 [00:49<00:33,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████    | 403/661 [00:49<00:33,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████    | 404/661 [00:49<00:33,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████▏   | 405/661 [00:49<00:33,  7.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  61%|██████▏   | 406/661 [00:49<00:33,  7.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 407/661 [00:49<00:33,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 408/661 [00:49<00:33,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 409/661 [00:50<00:33,  7.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 410/661 [00:50<00:33,  7.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 411/661 [00:50<00:33,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 412/661 [00:50<00:32,  7.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  62%|██████▏   | 413/661 [00:50<00:32,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 414/661 [00:50<00:32,  7.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 415/661 [00:50<00:32,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 416/661 [00:50<00:32,  7.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 417/661 [00:51<00:31,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 418/661 [00:51<00:31,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  63%|██████▎   | 419/661 [00:51<00:31,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▎   | 420/661 [00:51<00:31,  7.73it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▎   | 421/661 [00:51<00:31,  7.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▍   | 422/661 [00:51<00:30,  7.74it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▍   | 423/661 [00:51<00:30,  7.77it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▍   | 424/661 [00:52<00:30,  7.74it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▍   | 425/661 [00:52<00:30,  7.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  64%|██████▍   | 426/661 [00:52<00:30,  7.79it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▍   | 427/661 [00:52<00:30,  7.77it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▍   | 428/661 [00:52<00:30,  7.74it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▍   | 429/661 [00:52<00:30,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▌   | 430/661 [00:52<00:30,  7.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▌   | 431/661 [00:52<00:30,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  65%|██████▌   | 432/661 [00:53<00:29,  7.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▌   | 433/661 [00:53<00:29,  7.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▌   | 434/661 [00:53<00:29,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▌   | 435/661 [00:53<00:29,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▌   | 436/661 [00:53<00:29,  7.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▌   | 437/661 [00:53<00:29,  7.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▋   | 438/661 [00:53<00:29,  7.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  66%|██████▋   | 439/661 [00:53<00:29,  7.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 440/661 [00:54<00:29,  7.50it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 441/661 [00:54<00:29,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 442/661 [00:54<00:29,  7.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 443/661 [00:54<00:29,  7.50it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 444/661 [00:54<00:28,  7.53it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 445/661 [00:54<00:28,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  67%|██████▋   | 446/661 [00:54<00:27,  7.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 447/661 [00:55<00:27,  7.75it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 448/661 [00:55<00:27,  7.73it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 449/661 [00:55<00:27,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 450/661 [00:55<00:27,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 451/661 [00:55<00:27,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  68%|██████▊   | 452/661 [00:55<00:27,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▊   | 453/661 [00:55<00:27,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▊   | 454/661 [00:55<00:27,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▉   | 455/661 [00:56<00:26,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▉   | 456/661 [00:56<00:26,  7.78it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▉   | 457/661 [00:56<00:26,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▉   | 458/661 [00:56<00:26,  7.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  69%|██████▉   | 459/661 [00:56<00:26,  7.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|██████▉   | 460/661 [00:56<00:26,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|██████▉   | 461/661 [00:56<00:26,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|██████▉   | 462/661 [00:57<00:26,  7.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|███████   | 463/661 [00:57<00:26,  7.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|███████   | 464/661 [00:57<00:25,  7.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|███████   | 465/661 [00:57<00:25,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  70%|███████   | 466/661 [00:57<00:25,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████   | 467/661 [00:57<00:25,  7.50it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████   | 468/661 [00:57<00:25,  7.46it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████   | 469/661 [00:57<00:25,  7.40it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████   | 470/661 [00:58<00:25,  7.41it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████▏  | 471/661 [00:58<00:25,  7.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  71%|███████▏  | 472/661 [00:58<00:25,  7.45it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 473/661 [00:58<00:25,  7.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 474/661 [00:58<00:24,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 475/661 [00:58<00:24,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 476/661 [00:58<00:24,  7.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 477/661 [00:59<00:24,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 478/661 [00:59<00:24,  7.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  72%|███████▏  | 479/661 [00:59<00:23,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 480/661 [00:59<00:23,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 481/661 [00:59<00:23,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 482/661 [00:59<00:23,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 483/661 [00:59<00:23,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 484/661 [00:59<00:23,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  73%|███████▎  | 485/661 [01:00<00:23,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▎  | 486/661 [01:00<00:23,  7.53it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▎  | 487/661 [01:00<00:23,  7.34it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▍  | 488/661 [01:00<00:23,  7.38it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▍  | 489/661 [01:00<00:23,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▍  | 490/661 [01:00<00:22,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▍  | 491/661 [01:00<00:22,  7.48it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  74%|███████▍  | 492/661 [01:00<00:22,  7.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▍  | 493/661 [01:01<00:22,  7.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▍  | 494/661 [01:01<00:22,  7.45it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▍  | 495/661 [01:01<00:21,  7.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▌  | 496/661 [01:01<00:21,  7.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▌  | 497/661 [01:01<00:21,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▌  | 498/661 [01:01<00:21,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  75%|███████▌  | 499/661 [01:01<00:21,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▌  | 500/661 [01:02<00:21,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▌  | 501/661 [01:02<00:20,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▌  | 502/661 [01:02<00:20,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▌  | 503/661 [01:02<00:20,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▌  | 504/661 [01:02<00:20,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  76%|███████▋  | 505/661 [01:02<00:20,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 506/661 [01:02<00:20,  7.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 507/661 [01:02<00:20,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 508/661 [01:03<00:20,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 509/661 [01:03<00:19,  7.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 510/661 [01:03<00:19,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 511/661 [01:03<00:19,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  77%|███████▋  | 512/661 [01:03<00:19,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 513/661 [01:03<00:19,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 514/661 [01:03<00:19,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 515/661 [01:04<00:19,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 516/661 [01:04<00:19,  7.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 517/661 [01:04<00:18,  7.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  78%|███████▊  | 518/661 [01:04<00:18,  7.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▊  | 519/661 [01:04<00:18,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▊  | 520/661 [01:04<00:18,  7.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▉  | 521/661 [01:04<00:18,  7.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▉  | 522/661 [01:04<00:18,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▉  | 523/661 [01:05<00:18,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▉  | 524/661 [01:05<00:17,  7.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  79%|███████▉  | 525/661 [01:05<00:17,  7.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|███████▉  | 526/661 [01:05<00:17,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|███████▉  | 527/661 [01:05<00:17,  7.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|███████▉  | 528/661 [01:05<00:17,  7.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|████████  | 529/661 [01:05<00:17,  7.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|████████  | 530/661 [01:05<00:17,  7.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|████████  | 531/661 [01:06<00:16,  7.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  80%|████████  | 532/661 [01:06<00:16,  7.78it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████  | 533/661 [01:06<00:15,  8.04it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████  | 534/661 [01:06<00:15,  8.43it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████  | 535/661 [01:06<00:14,  8.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████  | 536/661 [01:06<00:14,  8.93it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████  | 537/661 [01:06<00:13,  9.16it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  81%|████████▏ | 538/661 [01:06<00:13,  9.29it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 539/661 [01:06<00:13,  9.34it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 540/661 [01:07<00:12,  9.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 541/661 [01:07<00:12,  9.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 542/661 [01:07<00:12,  9.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 543/661 [01:07<00:12,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 544/661 [01:07<00:12,  9.48it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  82%|████████▏ | 545/661 [01:07<00:12,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 546/661 [01:07<00:11,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 547/661 [01:07<00:11,  9.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 548/661 [01:07<00:11,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 549/661 [01:08<00:11,  9.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 550/661 [01:08<00:11,  9.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  83%|████████▎ | 551/661 [01:08<00:11,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▎ | 552/661 [01:08<00:11,  9.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▎ | 553/661 [01:08<00:11,  9.48it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▍ | 554/661 [01:08<00:11,  9.48it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▍ | 555/661 [01:08<00:11,  9.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▍ | 556/661 [01:08<00:11,  9.45it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▍ | 557/661 [01:08<00:10,  9.47it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  84%|████████▍ | 558/661 [01:08<00:10,  9.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▍ | 559/661 [01:09<00:10,  9.53it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▍ | 560/661 [01:09<00:10,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▍ | 561/661 [01:09<00:10,  9.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▌ | 562/661 [01:09<00:10,  9.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▌ | 563/661 [01:09<00:10,  9.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▌ | 564/661 [01:09<00:09,  9.76it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  85%|████████▌ | 565/661 [01:09<00:09,  9.74it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▌ | 566/661 [01:09<00:09,  9.77it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▌ | 567/661 [01:09<00:09,  9.80it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▌ | 568/661 [01:09<00:09,  9.82it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▌ | 569/661 [01:10<00:09,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▌ | 570/661 [01:10<00:09,  9.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  86%|████████▋ | 571/661 [01:10<00:09,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 572/661 [01:10<00:09,  9.43it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 573/661 [01:10<00:09,  9.28it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 574/661 [01:10<00:09,  9.32it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 575/661 [01:10<00:09,  9.26it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 576/661 [01:10<00:09,  9.20it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 577/661 [01:10<00:09,  8.95it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  87%|████████▋ | 578/661 [01:11<00:09,  8.92it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 579/661 [01:11<00:09,  9.03it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 580/661 [01:11<00:08,  9.07it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 581/661 [01:11<00:08,  9.20it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 582/661 [01:11<00:08,  9.39it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 583/661 [01:11<00:08,  9.44it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  88%|████████▊ | 584/661 [01:11<00:08,  9.50it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▊ | 585/661 [01:11<00:07,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▊ | 586/661 [01:11<00:07,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▉ | 587/661 [01:12<00:07,  9.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▉ | 588/661 [01:12<00:07,  9.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▉ | 589/661 [01:12<00:07,  9.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▉ | 590/661 [01:12<00:07,  9.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  89%|████████▉ | 591/661 [01:12<00:07,  9.75it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|████████▉ | 592/661 [01:12<00:07,  9.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|████████▉ | 593/661 [01:12<00:07,  9.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|████████▉ | 594/661 [01:12<00:06,  9.73it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|█████████ | 595/661 [01:12<00:06,  9.77it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|█████████ | 596/661 [01:12<00:06,  9.72it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|█████████ | 597/661 [01:13<00:06,  9.78it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  90%|█████████ | 598/661 [01:13<00:06,  9.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████ | 599/661 [01:13<00:06,  9.48it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████ | 600/661 [01:13<00:06,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████ | 601/661 [01:13<00:06,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████ | 602/661 [01:13<00:06,  9.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████ | 603/661 [01:13<00:06,  9.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  91%|█████████▏| 604/661 [01:13<00:05,  9.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 605/661 [01:13<00:05,  9.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 606/661 [01:13<00:05,  9.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 607/661 [01:14<00:05,  9.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 608/661 [01:14<00:05,  9.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 609/661 [01:14<00:05,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 610/661 [01:14<00:05,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  92%|█████████▏| 611/661 [01:14<00:05,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 612/661 [01:14<00:05,  9.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 613/661 [01:14<00:05,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 614/661 [01:14<00:04,  9.66it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 615/661 [01:14<00:04,  9.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 616/661 [01:15<00:04,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 617/661 [01:15<00:04,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  93%|█████████▎| 618/661 [01:15<00:04,  9.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▎| 619/661 [01:15<00:04,  9.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▍| 620/661 [01:15<00:04,  9.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▍| 621/661 [01:15<00:04,  9.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▍| 622/661 [01:15<00:04,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▍| 623/661 [01:15<00:03,  9.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  94%|█████████▍| 624/661 [01:15<00:03,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▍| 625/661 [01:15<00:03,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▍| 626/661 [01:16<00:03,  9.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▍| 627/661 [01:16<00:03,  9.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▌| 628/661 [01:16<00:03,  9.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▌| 629/661 [01:16<00:03,  9.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▌| 630/661 [01:16<00:03,  9.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  95%|█████████▌| 631/661 [01:16<00:03,  9.60it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▌| 632/661 [01:16<00:03,  9.61it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▌| 633/661 [01:16<00:02,  9.67it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▌| 634/661 [01:16<00:02,  9.64it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▌| 635/661 [01:17<00:02,  9.69it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▌| 636/661 [01:17<00:02,  9.68it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  96%|█████████▋| 637/661 [01:17<00:02,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 638/661 [01:17<00:02,  9.58it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 639/661 [01:17<00:02,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 640/661 [01:17<00:02,  9.56it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 641/661 [01:17<00:02,  9.59it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 642/661 [01:17<00:01,  9.56it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 643/661 [01:17<00:01,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  97%|█████████▋| 644/661 [01:17<00:01,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 645/661 [01:18<00:01,  9.55it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 646/661 [01:18<00:01,  9.49it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 647/661 [01:18<00:01,  9.52it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 648/661 [01:18<00:01,  9.54it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 649/661 [01:18<00:01,  9.51it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 650/661 [01:18<00:01,  9.57it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  98%|█████████▊| 651/661 [01:18<00:01,  9.62it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▊| 652/661 [01:18<00:00,  9.63it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▉| 653/661 [01:18<00:00,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▉| 654/661 [01:18<00:00,  9.71it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▉| 655/661 [01:19<00:00,  9.70it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▉| 656/661 [01:19<00:00,  9.75it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors:  99%|█████████▉| 657/661 [01:19<00:00,  9.65it/s][A

Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors: 100%|█████████▉| 658/661 [01:19<00:00,  9.62it/s][A
Loading /home/weights/GLM-5.1-w4a8/quant_model_weights-00091-of-00099.safetensors: 100%|██████████| 661/661 [01:19<00:00,  8.32it/s]

Loading fake quant : 100%|██████████| 91/91 [1:46:09<00:00, 79.31s/it]
Loading fake quant : 100%|██████████| 91/91 [1:46:09<00:00, 69.99s/it]
2026-05-30 09:53:53,016 - msmodelslim.model.glm_5 - INFO - Create model with 79 layers successfully at first
2026-05-30 09:54:38,698 - msmodelslim.core.runner.layer_wise_runner - INFO - Init model success
2026-05-30 09:54:38,698 - msmodelslim.core.runner.layer_wise_runner - INFO - -------------------start run eval------------------------
2026-05-30 11:39:11,655 - msmodelslim.core.runner.layer_wise_runner - INFO - eval question: what is deeplearning
2026-05-30 11:39:11,655 - msmodelslim.core.runner.layer_wise_runner - INFO - eval result: 4j?
Deeplearning4
2026-05-30 11:40:05,636 - msmodelslim.core.quant_service.modelslim_v1 - INFO - ==========QUANTIZATION: END==========
2026-05-30 11:40:05,636 - msmodelslim.app.naive_quantization - INFO - ===========SUCCESS===========
sys:1: DeprecationWarning: builtin type swigvarlink has no __module__ attribute



