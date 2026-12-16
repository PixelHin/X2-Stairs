# X2 Ultra-N v11 Stage B v4（備用）：修垂直塌陷（2026-12-15）

**先不要解壓。** 這是備用包：等 v3 長訓最終 log 判讀後，
若 episode length 仍遠低於 400、base_height 終止仍主導，
才解壓覆蓋並由 v3 最新 checkpoint resume。若 v3 最終明顯
改善（episode 過 400 向 900 走），繼續 v3，不要換 v4。

## 為什麼要 v4（實測，2026-12-15 v3 中途迭代 3582/4650）
v3 修好了傾倒：bad_orientation 終止 0.7046 → **0.0126**，
episode 132.52 → **177.98**，error_vel_xy **0.0549**，
com_stance 0.0008 → 0.0020。但跌法換了：base_height 終止
**0.9912**——上半身直立、骨盆垂直沉到 0.50 m 終止線。
粗略換算（log 值約為每集總和/1000）：正常行走骨盆約
0.66 m、單腳支撐只佔約 10% 步數、雙腳支撐約 67%，
仍是拖步為主。舊 base_height_maintenance 是 target 0.70、
std 0.06 的高斯獎勵，骨盆沉到 0.55 m 時只剩約 0.002，
最需要爬回高度時梯度反而消失。

## v4 改動（介面不變：obs 244、action 15、手臂鎖定）
- **height_floor**（新增，權重 -30）：骨盆低於 0.62 m 才罰，
  罰款 = (0.62 − z)²；正常高度約 0.66 m 完全不罰，
  沉得越深罰得越重，一路有梯度到 0.50 m 終止線。
- **base_height_maintenance**：權重 0.5 → **1.0**、
  std 0.06 → **0.12**（0.55 m 時獎勵約 0.21，不再消失）。
- **com_stance**：權重 0.5 → **0.8**、std 0.10 → **0.12**
  （中途橫向偏移約 12 cm，舊 std 梯度偏弱）。
- **single_support** 0.8 → **1.2**、**double_support**
  -0.2 → **-0.4**：打破雙腳拖步。
- 直立獎勵不變（flat_orientation -4.0、torso_tilt -1.5，
  已證明有效，不同時改太多變數）；tracking / forward_progress /
  stillness / waist_counter / alive / 終止懲罰全部保留。
- Resume 探索 std 0.25 不變。Smoke log 應見新增
  Episode_Reward/height_floor（初期接近 0 或小負值屬正常，
  沉下去才明顯負）。中途判準：episode 過 400、
  base_height 終止由 0.99 明顯下降、single_support 上升、
  error_vel_xy 維持低位。驗收門檻不變（eval_walk + MuJoCo
  pd-scale 0.8/1.0/1.2），不可上真機。

---
# X2 Ultra-N v11 Stage B v3：腰部反向擺動＋步態獎勵（2026-12-15）

目標順序：**站穩（Stage A 已過）→ 走路（本包）→ 單級 → 連續樓梯。**

## 為什麼要 v3（實測，2026-12-15）
Stage B v2 中途（迭代 2676/3249）證明它肯走、跟得上指令：
error_vel_xy **0.0391**、forward_progress 上升、stillness 近零。
但存活崩了：episode length **137.69**、bad_orientation 終止
**0.8033**、feet_clearance 約 0。MuJoCo 重播影片：邁幾步、
上半身前傾左右搖晃、幾秒倒下。走得動，但平衡不行。

Li 步行指引（2026-12-15）：舉前左腳同時舉右手、保持上半身
平衡、重心移到前腳、後腳收向前再舉右腳同時舉左手、無時無刻
保持上半身平衡。Li 決定：**不擴手臂關節**（手臂保持鎖定、
15 關節介面不變、checkpoint 可接續），用**腰部反向擺動**代替
手臂擺動，配合步態獎勵引導重心轉移和上半身直立。

## v3 改動（介面不變：obs 244、action 15、height scan、手臂鎖定）
- **waist_counter**（權重 0.3，新增）：獎勵 waist_yaw 與左右
  hip_pitch 差反相，公式
  `clamp(-waist_yaw × (left_hip_pitch − right_hip_pitch), 0, 0.05)/0.05`，
  即左腳向前時腰向反方向扭，代替右手向前擺。雙腳併攏站立時
  hip 差約 0，扭腰刷不到分；零指令 env 不計。
  注意符號假設：若 MuJoCo 影片見腰是跟前腳同方向扭（不是反向），
  把 mdp.py `waist_counter_rotation` 的負號去掉再訓。
- **com_stance**（權重 0.5，新增）：單腳支撐時獎勵骨盆橫向移到
  支撐腳上方，公式 `exp(-(y/0.10)²)`，y 是支撐腳在身體座標的
  橫向偏移（骨盆在兩腳中間 |y| 約半髖寬、低分；移到支撐腳
  上方 y 約 0、滿分）。只獎橫向、不獎縱向（行走時重心是
  經過支撐腳，鎖死縱向會阻前進）。
- **上半身直立加強**：flat_orientation -2.5 → **-4.0**、
  ang_vel_xy -0.15 → **-0.25**、新增 torso_tilt -1.5
  （傾角 sin² 懲罰，傾得越多罰得越重）。
- **交替步態加強**：feet_clearance 1.0 → **2.0**（目標高
  0.10 → 0.08 m，梯度易學）、feet_air_time 1.0 → 1.5、
  single_support 0.5 → 0.8、新增 double_support -0.2
  （有指令時雙腳著地小罰，課稅拖步；權重小，因為真步態
  本來有短暫雙支撐）、both_airborne -2.0 保留。
- **存活價值提高**：alive 0.5 → **0.75**、跌倒終止懲罰
  -5.0 → **-8.0**。
- 保留 v2 核心：track_lin_vel_xy 5.0、forward_progress 封頂
  3.0、stillness -2.0、standing envs 10%。
- 指令收窄：lin_vel_x 0.2–0.6 → **0.2–0.5**（先平衡、後速度）；
  lin_vel_y ±0.1、ang_vel_z ±0.3 不變。
- DR 中等不變。PPO：resume 探索 std 重置 **0.25**（v2 是 0.3；
  v2 已學會邁步，少些探索保平衡）；entropy 0.001、lr 7e-4、
  action clip [-1, 1]、每 50 迭代存 checkpoint。

## 關節順序警告（重要）
訓練介面是 articulation 順序（左右交錯加腰穿插，preserve_order
未設定）。**不要加 preserve_order=True**，會令所有 checkpoint
resume 失效。export_onnx.py 和 MuJoCo replay_mujoco.py 必須用
修正版（同一順序 + action clip [-1, 1]）。

## 安裝
解壓本包覆蓋
`C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task`，
**保留 assets\x2_ultra.usd，不要刪除**。
注意 Stage B log 在 `x2-isaaclab-task\logs\`，不在 `C:\IsaacLab\logs`。

## 訓練流程（cmd，不是 PowerShell）
先等 v2 跑完（約迭代 3249），找 v2 最新 run 和 checkpoint：
```cmd
set PYTHONPATH=C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task
cd /d C:\Users\rain.li\StudioProjects\Agibot\X2-Climbing\x2-isaaclab-task
dir /b /od logs\rsl_rl\x2_walk
dir /b /od logs\rsl_rl\x2_walk\<v2最新run>
```
把下面 `<v2最新run>` 和 `<v2最新model>` 換成上面查到的確切名稱
（例如 model_3249.pt，以實際最新為準，不要猜）。

Smoke test（10 迭代，resume v2 最新 checkpoint）：
```cmd
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 10 --resume logs\rsl_rl\x2_walk\<v2最新run>\<v2最新model>
```
Smoke 正常訊號：log 出現 Episode_Reward/waist_counter、
com_stance、torso_tilt、double_support 四項新獎勵；無
WARNING／traceback（特別留意 joint/body 名稱 lookup 的
ValueError）。初期獎勵下跌屬正常（新懲罰在課稅傾倒）。

長訓練（1500 迭代，4096 envs，約 1.5 小時）：
```cmd
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\train.py --task walk --num_envs 4096 --max_iterations 1500 --resume logs\rsl_rl\x2_walk\<v2最新run>\<v2最新model>
```
OOM 就退 2048 envs。中途約新 run 迭代 750 貼 log 檢查：
- **episode length 由 137.69 上升、過 400**（最重要）
- **bad_orientation 終止由 0.8033 明顯下降**
- error_vel_xy 維持低位（<0.15 左右，不要為平衡犧牲到站著不動）
- feet_clearance／single_support 明顯 >0、waist_counter／
  com_stance >0（腰反擺和重心轉移學到了）
- stillness 不回升大負值（沒有退回站著不動）

## 驗收（兩關全過才算 Stage B 過）
1. Isaac eval_walk（最新 checkpoint，指令 0.3 同 0.5）：
```cmd
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\eval_walk.py --checkpoint logs\rsl_rl\x2_walk\<新run>\model_<最新>.pt --command 0.3
"C:\Users\rain.li\AppData\Local\miniconda3\envs\env_isaaclab\python.exe" scripts\eval_walk.py --checkpoint logs\rsl_rl\x2_walk\<新run>\model_<最新>.pt --command 0.5
```
PASS = 存活 ≥0.90、episode ≥900、前進 ≥3 m（0.3）／≥5 m（0.5）、
速度誤差 <0.15。
2. MuJoCo 重播（修正版 replay_mujoco.py，先 export ONNX 用確切
   checkpoint 路徑）：平地 command 0.3 存活 >10 秒，pd-scale
   0.8／1.0／1.2 三檔全過，並看 summary 距離（>10 秒應前進約
   3 m 上下，站著不動不算過）和步態影片（上半身直立、左右腳
   交替、腰有反向擺動、無跳躍）。

## 失敗解讀
- episode length 不升、bad_orientation 終止不降：直立懲罰仍不夠
  或探索太激進，降噪聲 std 到 0.2 或再加 flat_orientation。
- 存活升但 error_vel_xy 大升、stillness 回大負值：退回站著不動，
  alive／直立加太重，調回 alive 0.5 或減 torso_tilt。
- waist_counter 長期約 0 但步態在改善：腰反擺沒學到或符號反了，
  看 MuJoCo 影片腰扭方向，必要時翻 mdp.py 符號。
- Isaac 過、MuJoCo 跌：Sim2Sim 差距，檢查 pd 三檔同步態影片，
  不要直接上真機。

未上真機、不可部署。Stage B 過關後才做 Stage C 單級樓梯。
