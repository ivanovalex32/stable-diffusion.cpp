# Wan2.2-VACE-Fun-A14B — исследовательские заметки

> Внутренние заметки для ветки `feature/wan22-vace` (Gitea: ivanov.alex.32/stable-diffusion.cpp).
> В апстрим-PR не включать.

## Цель

Поддержка модели **alibaba-pai/Wan2.2-VACE-Fun-A14B** (Apache-2.0) в stable-diffusion.cpp:
контроль генерации видео (Canny/Depth/Pose/MLSD/траектория) + subject reference поверх
базовой Wan2.2-T2V-A14B, схема VACE (в sd.cpp VACE уже реализован для Wan2.1).

- Веса: https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B
  (low_noise 34.7GB + high_noise 34.7GB safetensors, BF16; + Wan2.1 VAE + umt5-xxl)
- Эталонный GGUF: https://huggingface.co/QuantStack/Wan2.2-VACE-Fun-A14B-GGUF
- Код модели (VideoX-Fun): `videox_fun/models/wan_transformer3d_vace.py`,
  `videox_fun/pipeline/pipeline_wan2_2_vace_fun.py` в репо aigc-apps/VideoX-Fun.
  Локальные копии для сверки: /tmp/opencode/vxf_*.py

## Раскладка тензоров Fun (по заголовкам safetensors, /tmp/opencode/vace_hdr.bin, vace_hn_hdr.bin)

- Оба файла (low/high noise) идентичны по структуре: 1332 тензора, всё BF16.
  VACE-ветка обучена в ОБОИХ экспертах.
- Имена уже в «original wan»-нейминге sd.cpp — почти без переименований:
  - `text_embedding.0/.2`, `time_embedding.0/.2`, `time_projection.1`
  - `head.head.{weight[64,5120],bias[64]}`, `head.modulation[1,2,5120]`
  - 40 блоков `blocks.0..39`: `self_attn.{q,k,v,o}.{weight[5120,5120],bias[5120]}`,
    `self_attn.norm_{q,k}.weight[5120]`, `cross_attn.{q,k,v,o}+norm_{q,k}`,
    `ffn.0.weight[13824,5120]+bias`, `ffn.2.weight[5120,13824]+bias`,
    `norm3.{weight,bias}[5120]`, `modulation[1,6,5120]`.
    norm1/norm2 — без весов (как и в sd.cpp).
  - 8 vace-блоков `vace_blocks.0..7`: `after_proj.{w,b}` у всех, `before_proj.{w,b}`
    только у `vace_blocks.0`; остальное — как обычный блок.
  - `patch_embedding.weight[5120,16,1,2,2]+bias`; `vace_patch_embedding.weight[5120,96,1,2,2]+bias`
    → vace_in_dim=96.
- low_noise → префикс `model.diffusion_model.`; high_noise → `model.high_noise_diffusion_model.`

## Семантика сверена с кодом VideoX-Fun (vxf_wan_transformer3d*.py)

- norm1/norm2/norm3 = `nn.LayerNorm` (с вычитанием среднего); norm3 — elementwise_affine=True
  (weight+bias). В sd.cpp `ggml_norm` ТОЖЕ вычитает среднее (проверено:
  ggml/src/ggml-cpu/ops.cpp `ggml_compute_forward_norm_f32`) — семантика СОВПАДАЕТ,
  расхождения нет. norm_q/norm_k = RMSNorm (совпадает).
- `VaceWanAttentionBlock`: block_id==0 → `c = before_proj(c) + x`; у всех →
  `c_skip = after_proj(block(c))`; инъекция в основной поток `x += c_skip * vace_context_scale`
  на слоях vace_layers (0,5,...,35 при 40/8). В sd.cpp `VaceWanAttentionBlock`
  (wan.hpp:398) и forward vace-путь (wan.hpp:766-805) — ИДЕНТИЧНАЯ семантика,
  `vace_context_scale` ≡ `--vace-strength` (дефолт 1.0).
- `vace_patch_embedding` = Conv3d(96, 5120, (1,2,2), stride=(1,2,2)) — совпадает.

## Пайплайн (vxf_pipeline_wan2_2_vace_fun.py)

- MoE-переключение: `if t >= boundary * num_train_timesteps → high_noise (transformer_2),
  else low_noise (transformer)`. Дефолт `boundary = 0.875` (совпадает с wan22-t2v.json
  рецептом sd.cpp `moe_boundary: 0.875`).
- `vace_context_scale = 1.0` дефолт; `guidance_scale = 6` дефолт у Fun
  (у рецептов sd.cpp wan22 cfg=3 — не путать, это параметр запуска).
- vace_context = concat([vace_pixels, vace_masks], channels):
  - vace_pixels: inactive = frames*(1-m), reactive = frames*m, каждый VAE-encode (16ch),
    concat → 32ch; при subject_ref_images в начало по времени добавляются
    ref_latent (16ch) + zeros(16ch).
  - vace_masks: маска → space-to-depth 8x8 (permute(2,4,0,1,3)) → 64 канала,
    nearest-exact по времени до латентной глубины; при ref — доп. кадр нулей.
  - Итого 32 + 64 = 96 = vace_in_dim. DGL-шаблон sd.cpp `video_wan.dgl` строит то же
    (all-ones маска 64ch для полной маски, pad 1 кадром при reference) — СОВПАДАЕТ.
- Сэмплер Fun: shift=5 (дефолт пайплайна). У wan21-vace.json рецепта flow_shift=16,
  у wan22-t2v.json — 12. Параметр для wan22-vace.json — НА СВЕРКУ
  (ориентир: официальный Wan2.2-VACE → как у Wan-AI; проверить карточку HF).

## Что уже есть в sd.cpp (проверено чтением)

- VACE-модель: wan.hpp (VaceWanAttentionBlock:398, vace-ветка Wan:594-614, forward:766-805),
  WanRunner при 40 слоях + t2v + vace_layers>0 → desc "Wan2.x-VACE-14B".
- Конфиг: `moe_boundary` (дефолт 0.875, config.h:100), `high_noise_steps` (config.h:196),
  `high_noise_diffusion_model_path` (config.h:81), `vace_strength` (config.h:~200).
- generation_video.cpp:63-127: флаги dual/fixed_high_steps, moe_boundary, vace_context.
- DGL video_wan.dgl:24-51: ветка flags.vace (inactive|reactive, reference_context,
  vace_masks, concat → vace_context).
- Рецепты: wan21-vace.json (vace-фичи, flow_shift 16), wan22-t2v.json (2 диффузионки,
  high_noise_steps -1, moe_boundary 0.875, flow_shift 12). wan22-vace.json — СОЗДАТЬ.
- Конвертер: src/convert.cpp (generic, ModelLoader, --convert-name → convert_tensor_name);
  name_conversion.cpp:1146 convert_diffusers_to_original_wan.

## План работ (ветка feature/wan22-vace)

1. Конвертация Fun → GGUF: 2 safetensors → 2 GGUF (префиксы model.diffusion_model. /
   model.high_noise_diffusion_model.). Имена уже native; проверить поддержку BF16→Q8/F16
   в convert.cpp и нужные флаги (--model-type? --convert-name?). Эталон — QuantStack GGUF.
2. Рецепт examples/server/recipes/wan22-vace.json на базе wan22-t2v.json + vace-фичи
   из wan21-vace.json (features vace/control_frames/init_image, moe_boundary 0.875,
   flow_shift — на сверку).
3. Проверка детекции версии/рецепта для wan22 (VERSION_WAN2 vs wan2_2_*), model_catalog.
4. Валидация на боксе (gfx1151): нумерика vs VideoX-Fun, VRAM, speed.

## Открытые вопросы

- flow_shift/shift для wan22-vace (Fun дефолт 5, но апстрим-рецепты wan22 используют 12;
  официальный Wan-AI Wan2.2-VACE-14B ещё не вышел).
- Точная команда/флаги convert.cpp для этой модели (BF16, префиксы, config из имён).
- cfg/guidance дефолт для рецепта (Fun: 6; sd.cpp wan22: 3).
- Нужна ли поддержка subject reference (ref_images) в DGL для wan22-vace (у wan21 есть
  flags.first/reference_context) — вероятно уже работает через init_image/first-frame.
