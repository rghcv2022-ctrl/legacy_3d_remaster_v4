# Legacy 3D Remaster v4

## 这版不是“增强”，而是“重绘”

`legacy_3d_remaster_v4` 是一个**独立项目**。

和 v3 最大的区别只有一句话：

- **v3**：尽量保留原画面，做清晰化、去噪、增强、稳像
- **v4**：把原视频当成**镜头 / 动作 / 构图 / 角色参考**，再用生成模型**重新绘画**

也就是说，v4 的目标不是“旧动画更清楚”，而是：

- 像老作品被今天重新制作了一遍
- 不只是画质提升，而是**视觉语言升级**
- 有现代 CG、现代灯光、现代材质、现代镜头设计的影子
- 甚至允许带一点“真人电影改编成高规格 3D 动画”的感觉

## 适合什么

- 老 3D 动画
- 老 CGI / 老游戏过场
- 低清年代感很重的动画片段
- 想做成“现代重制版”的素材

## v4 的核心思路

v4 默认走的是：

1. 读取视频
2. 轻度预处理（让输入更适合生成）
3. 把每帧送给 **Stable Diffusion WebUI / Forge API** 做 `img2img`
4. 用提示词把风格往“现代重绘”方向拉
5. 做轻度时序一致性约束，减少闪烁
6. 保留音频并重新封装输出

所以这版是**真正的模型重绘管线**，不是传统增强链。

## 当前后端

第一版 v4 现在支持：

- **AUTOMATIC1111 WebUI API**
- **Forge API**
- **本地 ONNX `sd_turbo` 目录**（例如 `AppData/Local/SDV2V/models/sd_turbo`）

也就是说，如果你本机已经有导出的 ONNX `sd_turbo` 管线，不一定非要先走 Forge checkpoint。

Forge / WebUI 默认地址：

```text
http://127.0.0.1:7860
```

## 你真正会用到的几个参数

- **Preset**：整体重绘风格方向
- **Prompt suffix**：你想额外强调的视觉气质
- **Negative prompt**：不想要的东西
- **Denoise strength**：越高越偏“重画”，越低越偏“保留原图”
- **Steps**：生成步数
- **Frame stride**：每隔几帧真正跑一次模型（省时间用）
- **Output scale**：输出尺寸倍率
- **Extra payload JSON**：给 ControlNet / IP-Adapter / 细节修复脚本等扩展传参

## 预设方向

目前内置了 5 个方向：

- `cinematic-3d-redraw`
  - 现代电影化 3D 动画重绘
  - 灯光、体积感、材质都更像新世代作品

- `toy-feature-remake`
  - 更像高规格 3D 大头娃娃 / 玩具电影路线
  - 适合你说的“真人电影也能改拍成 3D 大头娃娃动画”那种味道

- `neo-anime-cg`
  - 新一代 2.5D / 3D 动画风
  - 保留动画感，但不是老味道

- `live-action-stylized-cg`
  - 更靠近真人电影镜头语言的 3D 动画化表达
  - 更强调布光、景深、现实镜头质感

- `toonyou-feature-remake`
  - 专门给 ToonYou checkpoint 配的重制预设
  - 更偏角色讨喜、形体圆润、商业动画/大头娃娃感
  - 默认带 Forge + `toonyou_beta6.safetensors` + ControlNet canny
  - 默认参数：`denoise=0.35`、`steps=22`、`frame_stride=1`、`seed_mode=fixed`、`scale=1.0`

## 怎么启动

最推荐：

```text
run_gpu_gui.bat
```

或者命令行：

```powershell
python app.py --input input.mp4 --output output_v4.mp4 --backend-url http://127.0.0.1:7860 --preset cinematic-3d-redraw
```

## 启动 WebUI / Forge 的要求

你的生成后端需要开启 API，例如：

```text
webui-user.bat --api
```

或者 Forge 对应的 API 启动方式。

## 一个典型工作流

1. 先启动本地 SD WebUI / Forge，并加载合适模型
2. 打开这个项目 GUI
3. 选输入视频
4. 填后端地址
5. 选重绘预设
6. 根据素材调 `Denoise strength`
7. 如果需要 ControlNet，把 JSON 填到 `Extra payload`
8. 点 `Start Redraw`

如果你选的是 `toonyou-feature-remake`，GUI 会自动帮你带上更适合 ToonYou 的：

- Forge 后端
- `toonyou_beta6.safetensors` checkpoint
- 更偏 ToonYou 的 prompt / negative prompt
- 更保守稳定的 denoise / steps

## 关于“真的重画”这件事

如果你想要更强的“现代再制作感”，建议：

- 用更强的 3D / CG / cinematic checkpoint
- `Denoise strength` 往 `0.45 ~ 0.70` 试
- 配合 ControlNet（canny / depth / lineart）锁结构
- 配合 IP-Adapter / reference-only 锁角色
- 提示词里明确强调：
  - modern cinematic lighting
  - high-end 3d animated feature film
  - reimagined production design
  - premium materials, subsurface scattering, global illumination

## 目录说明

- `app.py`：GUI + CLI 入口
- `redraw_pipeline.py`：v4 真正的模型重绘管线
- `requirements.txt`：依赖
- `environment.yml`：conda 环境
- `setup_conda.bat`：创建环境
- `run_gui.bat`：检查环境再启动
- `run_gpu_gui.bat`：直接启动
- `example_extra_payload_controlnet.json`：ControlNet 示例负载

## 本地 sd_turbo 模式

如果你已经有类似下面这种目录：

```text
C:\Users\HAOTIAN ZHANG\AppData\Local\SDV2V\models\sd_turbo
```

并且里面是：

- `model_index.json`
- `unet/model.onnx`
- `text_encoder/model.onnx`
- `vae_decoder/model.onnx`
- `vae_encoder/model.onnx`

那么你可以在 GUI 里把：

- `Backend type` 设成 `local_sd_turbo_onnx`
- `Local ONNX model path` 指到这个目录
- `ONNX provider` 先用 `CUDAExecutionProvider`

这样就会直接使用本地 ONNX `sd_turbo` 做 img2img 重绘测试。

我已经在这台机器上做过一次本地冒烟测试，成功生成了输出图：

- `legacy_3d_remaster_v4/sd_turbo_smoketest.png`

不过当前 ONNX GPU 执行还有一个环境问题：缺少 `cudnn64_9.dll`，所以现在会回退到 CPU 执行。
这说明**功能已经通了**，但如果直接拿它跑整段视频，会偏慢。

## 已知限制

- 这版的“生成质量上限”很大程度取决于你加载的模型
- 逐帧生成成本明显高于 v3
- 没有专用视频生成模型时，仍然可能闪烁
- 但它已经从“增强”切换到了“重绘”路线

## 一句话

**v4 是把老作品拿来当参考，再用生成模型重做一遍视觉表达的项目。**
