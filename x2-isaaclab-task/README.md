# X2 Ultra-N 上樓梯 Isaac Lab 訓練任務（第六版，2026-12-11 修訂）

目標：Agibot X2 Ultra-N 上樓梯，級高 10–16 cm、級深 25 cm，只上不落。
官方 AimDK 只提供 ONNX 部署、不提供訓練，所以策略在這裡自行訓練，
之後匯出 ONNX 再用官方 x2_rl_deploy 在 MuJoCo 驗證。

**第一里程碑是平地站立／行走，不是即刻上樓梯。** 平地未學好之前不要跑樓梯任務。

> 未在你的機器實測。這包按 Isaac Lab v2.3.1 / Isaac Sim 5.1.0 的
> manager-based API 寫成，在無法運行 Isaac Lab 的環境中編寫，
> 只驗證了 Python 語法。第一次運行大機會有 API／路徑小錯誤，
> 把完整錯誤輸出貼回來逐個修。

## 內容
- `x2_stair/robot_cfg.py` — X2 articulation 設定（官方 v1.4.0 URDF 關節名／力矩上限；只控制雙腿＋腰 15 DoF，手臂／頭由 PD 保持預設姿勢）
- `x2_stair/env_cfg.py` — 平地與樓梯環境（觀測、獎勵、終止、域隨機化、樓梯地形課程：級深 0.25 m，級高由地形等級 0.05→0.16 m）
- `x2_stair/mdp.py` — 自訂獎勵（上樓梯進度、腳掌淨空、接觸）
- `x2_stair/agents.py` — RSL-RL PPO 設定（按 12 GB VRAM 調校）
- `scripts/train.py` — 訓練入口（flat / stairs）
- `scripts/convert_urdf.py` — URDF→USD 轉換包裝
- `assets/` — 官方 URDF 副本（只作參考；轉換時要用官方 repo 內連 meshes 的版本）

## 安裝（Windows PowerShell）
解壓到 `C:\x2-isaaclab-task`，然後：

```powershell
conda activate env_isaaclab
if (-not (Test-Path C:\agibot_x2_urdf)) { cd C:\; git clone --depth 1 https://github.com/AgibotTech/agibot_x2_urdf.git }
cd C:\IsaacLab
isaaclab.bat -p scripts\tools\convert_urdf.py C:\agibot_x2_urdf\X2_URDF-v1.4.0\X2-Ultra_simple_collision.urdf C:\x2-isaaclab-task\assets\x2_ultra.usd --merge-joints --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none --headless
```

注意：第一版的 `--make-instanceable` 不是 Isaac Lab v2.3 URDF 轉換器的參數
（那是 MJCF／mesh 轉換器的），會直接報 unrecognized arguments，請用上面第二版命令。
`--joint-target-type none` 是因為關節 PD 由 `robot_cfg.py` 定義，轉換時先停用預設 drive。
如果參數仍不同，先跑 `isaaclab.bat -p scripts\tools\convert_urdf.py --help` 看正確用法。

## 訓練：先平地
```powershell
conda activate env_isaaclab
cd C:\IsaacLab
$env:PYTHONPATH = "C:\x2-isaaclab-task"
isaaclab.bat -p C:\x2-isaaclab-task\scripts\train.py --task flat --headless --num_envs 1024 --max_iterations 1500
```

- 12 GB VRAM 先用 1024 個環境；穩定後可試 2048；CUDA out of memory 就降到 512。
- 先跑 10 個迭代確認無錯誤（`--max_iterations 10`），再跑正式訓練。
- 看 Mean reward 與 episode length 是否上升；checkpoint 在 `C:\IsaacLab\logs\rsl_rl\x2_flat\`。

## 訓練：再樓梯（平地學好之後）
```powershell
isaaclab.bat -p C:\x2-isaaclab-task\scripts\train.py --task stairs --headless --num_envs 1024 --max_iterations 3000 --resume C:\IsaacLab\logs\rsl_rl\x2_flat\<日期>\model_1499.pt
```

樓梯地形是 inverted pyramid stairs（中央平台在底部、四邊向上），
課程由低級高逐步到 16 cm。第六版修正：第五版及之前用的是普通
pyramid stairs，中央平台在頂部，向外走是落樓梯，會把策略訓練成
落樓梯而非上樓梯，請勿用舊版跑樓梯訓練。第六版同時把
stair_progress 改為獎勵向外（上行）速度、feet_clearance 改為相對
支撐腳高度計算。平地訓練不受影響，checkpoint 可照常 resume。

## 已知風險／預期錯誤
- URDF 轉換：mesh 路徑、fixed joint 合併、碰撞體可能出錯；simple_collision 版較適合訓練。
- 關節順序／預設姿勢符號：hip/knee/ankle 符號按 MuJoCo 原型假設，未在 Isaac 驗證；站不穩先查這裡。
- PD 增益是按力矩上限估的起點，不是官方值；抖動或太軟都要調 `robot_cfg.py`。
- 接觸感測器 prim 路徑（ankle_roll_link / pelvis / torso_link）如與 USD 結構不符會報錯，貼回錯誤調整。
- Isaac Lab API 細節（mdp 函數名、terrain 參數）如有出入，貼回 traceback。
- 策略目前是盲的（只有本體感測，沒有 height scan／相機）：平地里程碑沒問題，
  但上樓梯階段大機會需要加地形高度觀測，屆時觀測維度改變、平地 checkpoint 不能直接 resume，
  要預留重新訓練或做維度遷移。第二版先不加，避免未實測的感測器 API 擋住平地里程碑。
- 驅動 621.47 非驗證版 580.88，headless 訓練不受 RTX 渲染影響；要 GUI 畫面才考慮降版。

## 安全
訓練策略未過仿真驗證與安全門檻之前，**不要部署到真機**。
